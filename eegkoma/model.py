import mne
import numpy as np
from EntropyHub import FuzzEn, SampEn, ApEn
from antropy import perm_entropy
from pathlib import Path
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pandas as pd
import re
import seaborn as sns
import matplotlib.pyplot as plt
from collections import Counter

# Пути к данным (обновлённые)
path_to_edf = Path("E:/EGG_COMA/eegkoma/eeg_data")  # Папка с EDF-файлами
path_to_csv = Path("E:/EGG_COMA/eegkoma/Coma.csv")  # CSV-файл с метками

def extract_datetime_from_filename(filename):
    """Извлекает дату из имени файла EDF"""
    pattern = r"NeoRec_(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})\.edf"
    match = re.search(pattern, filename)
    if match:
        return [match.group(1), match.group(2), match.group(3), match.group(4), match.group(5)]
    return None

def get_file(pathdata: Path, pathcsv: Path):
    """Получаем словарь {уникальный ключ (дата+GCS): (путь к файлу, GCS)}"""
    common_dict = {}
    paths = list(pathdata.glob("*.edf"))
    
    # Читаем CSV файл построчно из-за нестандартного формата
    data_rows = []
    with open(pathcsv, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        for line in lines[1:]:  # Пропускаем заголовок
            line = line.strip().strip('"')
            if line:
                parts = line.split(',')
                # Формат: Patient_ID,Data,Eye response,Verbal response,Motor response,Total
                if len(parts) >= 6:
                    data_rows.append({
                        'Patient_ID': parts[0],
                        'Data': parts[1],
                        'Eye response': int(parts[2]),
                        'Verbal response': int(parts[3]),
                        'Motor response': int(parts[4]),
                        'Total': int(parts[5])
                    })
    
    for row in data_rows:
        # Парсим дату из CSV (формат: 2025.01.27.09.45)
        csv_date_str = str(row["Data"]).strip()
        csv_parts = csv_date_str.split('.')
        if len(csv_parts) >= 5:
            csv_date = csv_date_str  # Полная дата как строка
            total_key = int(row["Total"])
            
            for path in paths:
                file_date = extract_datetime_from_filename(path.name)
                if file_date:
                    # Формируем дату из файла для сравнения
                    file_date_str = f"{file_date[0]}.{file_date[1]}.{file_date[2]}.{file_date[3]}.{file_date[4]}"
                    
                    # Сравниваем год, месяц, день, час, минуту (без секунд)
                    if file_date_str == csv_date:
                        # Используем полную дату как уникальный ключ
                        unique_key = f"{csv_date}_{total_key}"
                        common_dict[unique_key] = (path, total_key)
                        break
    
    return common_dict

def coarse_graining_torch(signal, scale):
    """Укрупнение сигнала для мультимасштабной энтропии"""
    n = len(signal) // scale
    signal = signal[:n * scale]
    signal = signal.reshape(n, scale)
    return signal.mean(dim=1)

def multi_scale_perm_entropy_torch(signal, max_scale=10, order=3, device="cpu"):
    """Мультимасштабная перестановочная энтропия"""
    # Используем CPU если CUDA недоступна
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    
    signal = torch.tensor(signal, dtype=torch.float32, device=device)
    mspe_values = []

    for scale in range(1, max_scale + 1):
        n = len(signal) // scale
        if n < order + 1:
            continue
        signal_resized = signal[:n * scale]
        signal_resized = signal_resized.reshape(n, scale)
        coarse_signal = signal_resized.mean(dim=1)
        entropy = perm_entropy(coarse_signal.cpu().numpy(), order=order, normalize=True)
        mspe_values.append(entropy)

    return np.mean(mspe_values) if mspe_values else 0.0

def compute_entropy(segment):
    """Вычисляет различные типы энтропии для сегмента"""
    segment = segment.squeeze()
    
    try:
        mspe = multi_scale_perm_entropy_torch(segment)
        sampen = np.mean(SampEn(segment, m=2)[0])
        fuzzen = np.mean(FuzzEn(segment, m=2)[0])
    except Exception as e:
        print(f"Ошибка при вычислении энтропии: {e}")
        return None
    
    entropies = {
        "MSPE": mspe,
        "SampEn": sampen,
        "FuzzEn": fuzzen
    }
    
    return entropies

# Простая нейронная сеть для классификации
class GCSPredictor(nn.Module):
    def __init__(self, input_size, hidden_size=32, output_size=1):
        super(GCSPredictor, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = nn.Linear(hidden_size // 2, output_size)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return x

def main():
    print("="*60)
    print("АНАЛИЗ ЭЭГ И ПРОГНОЗИРОВАНИЕ GCS")
    print("(4 канала: Fp1, Fp2, T3, T4)")
    print("="*60)
    
    # Получаем словарь {уникальный ключ: (путь к файлу, GCS)}
    print("\nЗагрузка данных...")
    file_dict = get_file(path_to_edf, path_to_csv)
    unique_gcs = sorted(set([label for _, (_, label) in file_dict.items()]))
    print(f"Найдено {len(file_dict)} файлов с соответствующими метками GCS")
    print(f"Уникальные метки GCS: {unique_gcs}")
    print(f"Распределение по GCS:")
    gcs_counts = Counter([label for _, (_, label) in file_dict.items()])
    for gcs, count in sorted(gcs_counts.items()):
        print(f"  GCS={gcs}: {count} файл(ов)")
    
    # 4 канала вместо 1
    channels = ['Fp1', 'Fp2', 'T3', 'T4']
    data_labels = []
    feature_matrix = []
    
    print(f"\nИспользуемые каналы: {channels}")
    print("Вычисление энтропии для каждого файла...")
    
    for unique_key, (file_path, label) in tqdm(file_dict.items(), desc="Обработка EEG файлов"):
        try:
            raw = mne.io.read_raw_edf(str(file_path), preload=True, verbose=False)
            
            # Находим доступные каналы
            available_channels = [ch for ch in channels if ch in raw.ch_names]
            if not available_channels:
                print(f"Предупреждение: каналы {channels} не найдены в {file_path.name}")
                continue
            
            raw.pick(available_channels)
            raw.filter(0.5, 45, verbose=False)  # Фильтрация
            fs = int(raw.info['sfreq'])
            
            window_size = 30 * fs  # 30 секунд
            data = raw.get_data()  # shape: (n_channels, n_samples)
            
            n_windows = data.shape[1] // window_size
            if n_windows == 0:
                continue
            
            # Ограничиваем количество окон для ускорения
            max_windows = 10
            n_windows = min(n_windows, max_windows)
            
            # Усредняем признаки по всем каналам и окнам
            file_features = {'MSPE': [], 'SampEn': [], 'FuzzEn': []}
            
            for win_idx in range(n_windows):
                start = win_idx * window_size
                end = start + window_size
                
                for ch_idx in range(data.shape[0]):
                    win = data[ch_idx, start:end]
                    features = compute_entropy(win)
                    if features is not None:
                        for key in file_features:
                            if key in features and not np.isnan(features[key]):
                                file_features[key].append(features[key])
            
            # Усредняем по всем каналам и окнам
            if all(len(v) > 0 for v in file_features.values()):
                feature_vector = [
                    np.mean(file_features["MSPE"]),
                    np.mean(file_features["SampEn"]),
                    np.mean(file_features["FuzzEn"])
                ]
                feature_matrix.append(feature_vector)
                data_labels.append(int(label))
                
        except Exception as e:
            print(f"Ошибка при обработке {file_path}: {e}")
            continue
    
    if len(feature_matrix) == 0:
        print("Ошибка: не удалось извлечь признаки!")
        return
    
    X = np.array(feature_matrix)
    y = np.array(data_labels)
    
    print(f"\nВсего образцов: {len(X)}")
    print(f"Форма признаков: {X.shape}")
    print(f"Уникальные метки GCS: {np.unique(y)}")
    
    # Нормализация
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Разделение на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    
    print(f"\nОбучающая выборка: {len(X_train)}")
    print(f"Тестовая выборка: {len(X_test)}")
    
    # Преобразуем в тензоры PyTorch
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    X_test_tensor = torch.FloatTensor(X_test)
    y_test_tensor = torch.FloatTensor(y_test).unsqueeze(1)
    
    # Создаём DataLoader
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    
    # Модель
    model = GCSPredictor(input_size=3, hidden_size=32, output_size=1)
    criterion = nn.MSELoss()  # Регрессия для предсказания GCS
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Обучение
    print("\nОбучение модели...")
    epochs = 100
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if (epoch + 1) % 20 == 0:
            print(f"Эпоха {epoch+1}/{epochs}, Loss: {total_loss/len(train_loader):.4f}")
    
    # Оценка модели
    print("\nОценка модели...")
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_tensor).numpy().flatten()
    
    # Метрики
    mae = np.mean(np.abs(y_test - y_pred))
    rmse = np.sqrt(np.mean((y_test - y_pred)**2))
    correlation = np.corrcoef(y_test, y_pred)[0, 1]
    
    print(f"\n{'='*60}")
    print("РЕЗУЛЬТАТЫ:")
    print(f"{'='*60}")
    print(f"MAE (средняя абсолютная ошибка): {mae:.2f}")
    print(f"RMSE (среднеквадратичная ошибка): {rmse:.2f}")
    print(f"Корреляция Пирсона: {correlation:.3f}")
    
    # Сравнение предсказаний
    print(f"\nСравнение (первые 10):")
    print(f"{'Реальный GCS':<15} {'Предсказанный GCS':<20}")
    print("-"*35)
    for i in range(min(10, len(y_test))):
        print(f"{y_test[i]:<15} {y_pred[i]:.1f}")
    
    # Визуализация
    plt.figure(figsize=(12, 5))
    
    # График 1: Реальные vs Предсказанные
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_pred, alpha=0.6)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Реальный GCS')
    plt.ylabel('Предсказанный GCS')
    plt.title(f'Реальный vs Предсказанный GCS\nКорреляция: {correlation:.3f}')
    
    # График 2: Распределение ошибок
    plt.subplot(1, 2, 2)
    errors = y_test - y_pred
    plt.hist(errors, bins=15, edgecolor='black', alpha=0.7)
    plt.xlabel('Ошибка предсказания')
    plt.ylabel('Частота')
    plt.title(f'Распределение ошибок\nMAE: {mae:.2f}, RMSE: {rmse:.2f}')
    plt.axvline(x=0, color='r', linestyle='--')
    
    plt.tight_layout()
    plt.savefig('E:/EGG_COMA/eegkoma/analysis_results/model_results.png', dpi=150)
    plt.show()
    print("\nГрафик сохранён в analysis_results/model_results.png")

if __name__ == "__main__":
    main()
