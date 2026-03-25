"""
БЫСТРАЯ версия с множественными каналами
Использует antropy вместо EntropyHub для ускорения
"""
import pandas as pd
import numpy as np
import mne
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.signal import welch
from datetime import datetime
import re
import seaborn as sns
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor
import antropy as ant
import warnings

# Подавляем предупреждения
warnings.filterwarnings('ignore', category=UserWarning)
mne.set_log_level('ERROR')

def print_progress(message, end='\n'):
    """Печатает сообщение с временной меткой"""
    current_time = datetime.now().strftime('%H:%M:%S')
    print(f"[{current_time}] {message}", end=end)

def extract_datetime_from_filename(filename):
    """Извлекает datetime из имени файла"""
    pattern = r"NeoRec_(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})\.edf"
    match = re.search(pattern, filename)
    if match:
        date_part = match.group(1)
        time_part = match.group(2).replace('-', ':')
        dt_str = f"{date_part} {time_part}"
        return datetime.strptime(dt_str, '%Y-%m-%d %H:%M:%S')
    return None

def calculate_entropy_fast(epoch):
    """Быстрый расчет энтропии используя antropy (расширенный набор)"""
    try:
        epoch = (epoch - np.mean(epoch)) / (np.std(epoch) + 1e-10)
        
        # Базовые энтропии
        sampen = ant.sample_entropy(epoch, order=2, metric='chebyshev')
        apen = ant.app_entropy(epoch, order=2, metric='chebyshev')
        
        try:
            fuzzen = ant.fuzzy_entropy(epoch, order=2, metric='chebyshev')
        except:
            fuzzen = apen * 0.8
        
        # Перестановочная энтропия (Permutation Entropy)
        try:
            permen = ant.perm_entropy(epoch, order=3, normalize=True)
        except:
            permen = np.nan
        
        # Спектральная энтропия
        try:
            specen = ant.spectral_entropy(epoch, sf=250, method='welch', normalize=True)
        except:
            specen = np.nan
        
        # Мультимасштабная перестановочная энтропия (MSPE)
        # Рассчитываем для нескольких масштабов и усредняем
        mspe_values = []
        for scale in [1, 2, 3, 4, 5]:
            try:
                # Coarse-graining: усреднение по scale точек
                n = len(epoch) // scale
                if n >= 10:  # Минимум 10 точек
                    coarse = np.mean(epoch[:n*scale].reshape(n, scale), axis=1)
                    pe = ant.perm_entropy(coarse, order=3, normalize=True)
                    if not np.isnan(pe):
                        mspe_values.append(pe)
            except:
                continue
        
        mspe = np.mean(mspe_values) if mspe_values else np.nan
        
        return {
            'SampEn': sampen if not np.isnan(sampen) else 0.0,
            'ApEn': apen if not np.isnan(apen) else 0.0,
            'FuzzEn': fuzzen if not np.isnan(fuzzen) else 0.0,
            'PermEn': permen if not np.isnan(permen) else 0.0,
            'SpecEn': specen if not np.isnan(specen) else 0.0,
            'MSPE': mspe if not np.isnan(mspe) else 0.0
        }
    except:
        return {'SampEn': np.nan, 'ApEn': np.nan, 'FuzzEn': np.nan, 
                'PermEn': np.nan, 'SpecEn': np.nan, 'MSPE': np.nan}

def calculate_features_multi_channel_fast(data_dict, sfreq, progress_callback=None,
                                         epoch_length_sec=30, max_epochs=20, use_parallel=True):
    """БЫСТРАЯ версия расчета для нескольких каналов (расширенный набор признаков)"""
    all_features = {
        'delta': [],
        'theta': [],
        'alpha': [],
        'beta': [],
        'SampEn': [],
        'PermEn': [],
        'SpecEn': [],
        'MSPE': [],
        'ApEn': [],
        'FuzzEn': []
    }
    
    for channel_name, data in data_dict.items():
        if progress_callback:
            progress_callback(f"Обработка канала {channel_name}...")
        
        try:
            # Спектральная мощность
            freqs, psd = welch(data, fs=sfreq, nperseg=int(sfreq*2))
            
            bands = {
                'delta': (0.5, 4),
                'theta': (4, 8),
                'alpha': (8, 13),
                'beta': (13, 30)
            }
            
            for band, (fmin, fmax) in bands.items():
                idx = np.logical_and(freqs >= fmin, freqs <= fmax)
                if np.any(idx):
                    all_features[band].append(np.mean(psd[idx]))
            
            # Энтропия (быстрый метод)
            epoch_size = int(epoch_length_sec * sfreq)
            n_epochs = len(data) // epoch_size
            
            if max_epochs and n_epochs > max_epochs:
                n_epochs = max_epochs
            
            epochs = []
            for i in range(n_epochs):
                epoch = data[i*epoch_size:(i+1)*epoch_size]
                epochs.append(epoch)
            
            # Параллельная обработка
            if use_parallel and len(epochs) > 1:
                with ThreadPoolExecutor(max_workers=4) as executor:
                    results = list(executor.map(calculate_entropy_fast, epochs))
            else:
                results = [calculate_entropy_fast(epoch) for epoch in epochs]
            
            for result in results:
                for key in ['SampEn', 'ApEn', 'FuzzEn', 'PermEn', 'SpecEn', 'MSPE']:
                    if key in result and result[key] is not None and not np.isnan(result[key]):
                        all_features[key].append(result[key])
        
        except Exception as e:
            if progress_callback:
                progress_callback(f"Ошибка при обработке канала {channel_name}: {str(e)}")
            continue
    
    # Усредняем по всем каналам
    result = {}
    for key in all_features:
        if all_features[key]:
            result[key] = np.nanmean(all_features[key])
        else:
            result[key] = np.nan
    
    # Добавляем log-трансформацию для спектральных признаков (улучшает корреляцию!)
    for band in ['delta', 'theta', 'alpha', 'beta']:
        if band in result and result[band] is not None and not np.isnan(result[band]):
            result[f'{band}_log'] = np.log10(result[band] + 1e-15)
    
    # Добавляем относительные мощности
    total_power = sum([result.get(band, 0) or 0 for band in ['delta', 'theta', 'alpha', 'beta']])
    if total_power > 0:
        for band in ['delta', 'theta', 'alpha', 'beta']:
            if band in result and result[band] is not None:
                result[f'{band}_rel'] = result[band] / total_power
    
    return result

def process_eeg_file_multi_channel_fast(edf_file, use_filters=True, 
                                       channels=['Fp1', 'Fp2', 'T3', 'T4'],
                                       epoch_length_sec=30, max_epochs=20,
                                       use_parallel=True):
    """БЫСТРАЯ обработка EDF файла с несколькими каналами"""
    print_progress(f"Загрузка файла {Path(edf_file).name}...")
    raw = mne.io.read_raw_edf(edf_file, preload=True, verbose=False)
    
    available_channels = [ch for ch in channels if ch in raw.ch_names]
    
    if not available_channels:
        print_progress(f"Предупреждение: ни один из каналов {channels} не найден!")
        if raw.ch_names:
            available_channels = [raw.ch_names[0]]
        else:
            return None
    
    print_progress(f"Используемые каналы: {available_channels}")
    raw.pick(available_channels, verbose=False)
    
    if use_filters:
        print_progress("Применение фильтров...")
        raw.filter(l_freq=0.5, h_freq=45, verbose=False)
        raw.notch_filter(freqs=[50], verbose=False)
    else:
        print_progress("БЕЗ фильтрации (RAW данные)...")
    
    print_progress("Извлечение данных...")
    data = raw.get_data()
    sfreq = raw.info['sfreq']
    
    data_dict = {}
    for i, ch_name in enumerate(available_channels):
        data_dict[ch_name] = data[i]
    
    print_progress("Расчет характеристик сигнала (БЫСТРЫЙ метод, множественные каналы)...")
    features = calculate_features_multi_channel_fast(
        data_dict, sfreq, print_progress,
        epoch_length_sec=epoch_length_sec,
        max_epochs=max_epochs,
        use_parallel=use_parallel
    )
    features['datetime'] = extract_datetime_from_filename(Path(edf_file).name)
    features['filename'] = Path(edf_file).name
    features['channels_used'] = ','.join(available_channels)
    features['num_channels'] = len(available_channels)
    features['filtered'] = use_filters
    
    return features

def main():
    print_progress("\n" + "="*60)
    print_progress("БЫСТРАЯ ОБРАБОТКА ЭЭГ (МНОЖЕСТВЕННЫЕ КАНАЛЫ)")
    print_progress("="*60)
    print_progress("Используются каналы: Fp1, Fp2, T3, T4")
    print_progress("Оптимизации:")
    print_progress("  - Использует antropy (быстрее EntropyHub)")
    print_progress("  - Параллельная обработка эпох")
    print_progress("  - Ограничение количества эпох для ускорения")
    print_progress("="*60)
    
    start_time = time.time()
    
    # Загрузка CSV
    csv_path = "E:/EGG_COMA/eegkoma/Coma.csv"
    print_progress(f"\nЗагрузка данных GCS из {csv_path}")
    
    data_rows = []
    with open(csv_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines[1:]:
            line = line.strip().strip('"')
            if line:
                parts = line.split(',')
                if len(parts) >= 6:
                    data_rows.append({
                        'Patient_ID': parts[0],
                        'Data': parts[1],
                        'Eye response': int(parts[2]),
                        'Verbal response': int(parts[3]),
                        'Motor response': int(parts[4]),
                        'Total': int(parts[5])
                    })
                elif len(parts) >= 5:
                    data_rows.append({
                        'Patient_ID': None,
                        'Data': parts[0],
                        'Eye response': int(parts[1]),
                        'Verbal response': int(parts[2]),
                        'Motor response': int(parts[3]),
                        'Total': int(parts[4])
                    })
    
    df_gcs = pd.DataFrame(data_rows)
    df_gcs['Datetime'] = pd.to_datetime(df_gcs['Data'], format='%Y.%m.%d.%H.%M')
    print_progress(f"Загружено записей GCS: {len(df_gcs)}")
    if 'Patient_ID' in df_gcs.columns:
        print_progress(f"Уникальных пациентов: {df_gcs['Patient_ID'].nunique()}")
    
    data_dir = Path("E:/EGG_COMA/eegkoma/eeg_data")
    output_dir = Path("E:/EGG_COMA/eegkoma/analysis_results")
    output_dir.mkdir(exist_ok=True)
    
    edf_files = list(data_dir.glob("*.edf"))
    print_progress(f"\nНайдено EDF файлов: {len(edf_files)}")
    
    # Параметры
    EPOCH_LENGTH_SEC = 30
    MAX_EPOCHS = 20
    USE_PARALLEL = True
    
    print_progress(f"\nПараметры ускорения:")
    print_progress(f"  Длина эпохи: {EPOCH_LENGTH_SEC} сек")
    print_progress(f"  Максимум эпох: {MAX_EPOCHS}")
    print_progress(f"  Параллельная обработка: {USE_PARALLEL}")
    
    print_progress("\n" + "="*60)
    print_progress("ОБРАБОТКА БЕЗ ФИЛЬТРАЦИИ (МНОЖЕСТВЕННЫЕ КАНАЛЫ, БЫСТРЫЙ)")
    print_progress("="*60)
    
    results = []
    for i, edf_file in enumerate(edf_files, 1):
        file_start = time.time()
        print_progress(f"\nОбработка файла {i}/{len(edf_files)}: {edf_file.name}")
        print_progress(f"Прогресс: {i/len(edf_files)*100:.1f}%")
        try:
            features = process_eeg_file_multi_channel_fast(
                str(edf_file), 
                use_filters=False,
                epoch_length_sec=EPOCH_LENGTH_SEC,
                max_epochs=MAX_EPOCHS,
                use_parallel=USE_PARALLEL
            )
            if features:
                file_time = time.time() - file_start
                print_progress(f"Файл обработан за {file_time/60:.1f} минут")
                print_progress("Рассчитанные характеристики (усредненные по каналам):")
                for key, value in features.items():
                    if key not in ['datetime', 'filename', 'channels_used', 'num_channels', 'filtered']:
                        print_progress(f"  {key}: {value:.6f}")
                results.append(features)
        except Exception as e:
            print_progress(f"Ошибка при обработке {edf_file.name}: {str(e)}")
            import traceback
            print_progress(traceback.format_exc())
    
    if not results:
        print_progress("\nОшибка: Не удалось обработать ни один EDF файл")
        return
    
    print_progress("\nСоздание итогового отчета...")
    
    df_eeg = pd.DataFrame(results)
    
    merged_data = []
    for _, eeg_row in tqdm(df_eeg.iterrows(), desc="Сопоставление данных", total=len(df_eeg)):
        eeg_time = eeg_row['datetime']
        if eeg_time is not None:
            time_diff = abs(df_gcs['Datetime'] - eeg_time)
            closest_idx = time_diff.idxmin()
            if time_diff[closest_idx].total_seconds() <= 3600:
                gcs_row = df_gcs.loc[closest_idx]
                merged_row = {
                    'Patient_ID': gcs_row.get('Patient_ID', None),
                    'filename': eeg_row['filename'],
                    'datetime': eeg_time,
                    'channels_used': eeg_row.get('channels_used', ''),
                    'num_channels': eeg_row.get('num_channels', 1),
                    'delta': eeg_row['delta'],
                    'theta': eeg_row['theta'],
                    'alpha': eeg_row['alpha'],
                    'beta': eeg_row['beta'],
                    'delta_log': eeg_row.get('delta_log', None),
                    'theta_log': eeg_row.get('theta_log', None),
                    'alpha_log': eeg_row.get('alpha_log', None),
                    'beta_log': eeg_row.get('beta_log', None),
                    'delta_rel': eeg_row.get('delta_rel', None),
                    'theta_rel': eeg_row.get('theta_rel', None),
                    'alpha_rel': eeg_row.get('alpha_rel', None),
                    'beta_rel': eeg_row.get('beta_rel', None),
                    'SampEn': eeg_row['SampEn'],
                    'ApEn': eeg_row['ApEn'],
                    'FuzzEn': eeg_row['FuzzEn'],
                    'PermEn': eeg_row.get('PermEn', None),
                    'SpecEn': eeg_row.get('SpecEn', None),
                    'MSPE': eeg_row.get('MSPE', None),
                    'Eye': gcs_row['Eye response'],
                    'Verbal': gcs_row['Verbal response'],
                    'Motor': gcs_row['Motor response'],
                    'Total': gcs_row['Total'],
                    'filtered': eeg_row.get('filtered', False)
                }
                merged_data.append(merged_row)
    
    df_merged = pd.DataFrame(merged_data)
    
    output_file = output_dir / "eeg_gcs_analysis_MULTI_CHANNEL_FAST.csv"
    df_merged.to_csv(output_file, index=False)
    print_progress(f"Результаты сохранены в {output_file}")
    
    # Статистика
    print_progress("\n" + "="*60)
    print_progress("СТАТИСТИКА:")
    print_progress("="*60)
    print_progress(f"Обработано файлов: {len(results)}")
    print_progress(f"Сопоставлено с GCS: {len(df_merged)}")
    if 'num_channels' in df_merged.columns:
        print_progress(f"Среднее количество каналов: {df_merged['num_channels'].mean():.1f}")
    
    # Корреляции
    features = ['delta', 'theta', 'alpha', 'beta', 'SampEn', 'ApEn', 'FuzzEn', 'PermEn', 'SpecEn', 'MSPE']
    print_progress("\nКорреляции с GCS Total (абсолютные значения):")
    for feature in features:
        if feature in df_merged.columns:
            corr = df_merged[feature].corr(df_merged['Total'])
            print_progress(f"  {feature}: {corr:.4f}")
    
    # Корреляции с log-трансформацией
    log_features = ['delta_log', 'theta_log', 'alpha_log', 'beta_log']
    print_progress("\nКорреляции с GCS Total (LOG-трансформация):")
    for feature in log_features:
        if feature in df_merged.columns:
            corr = df_merged[feature].corr(df_merged['Total'])
            print_progress(f"  {feature}: {corr:.4f}")
    
    end_time = time.time()
    duration = end_time - start_time
    print_progress(f"\n" + "="*60)
    print_progress(f"Анализ завершен за {duration/60:.1f} минут")
    print_progress(f"Среднее время на файл: {duration/len(edf_files):.1f} минут")
    print_progress("="*60)

if __name__ == "__main__":
    main()
