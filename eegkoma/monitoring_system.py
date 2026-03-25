"""
СИСТЕМА МОНИТОРИНГА СОСТОЯНИЯ ПАЦИЕНТА В РЕАЛЬНОМ ВРЕМЕНИ

Принцип работы:
1. Загружает обученную модель
2. Анализирует новую запись ЭЭГ
3. Сравнивает с предыдущими записями пациента
4. Выдает ПРЕДУПРЕЖДЕНИЕ если состояние ухудшается

Пороги предупреждений основаны на корреляции признаков с GCS.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import time
import warnings
warnings.filterwarnings('ignore')

# Пути
DATA_PATH = Path("E:/EGG_COMA/eegkoma/analysis_results/eeg_gcs_analysis_MULTI_CHANNEL_FAST.csv")
HISTORY_PATH = Path("E:/EGG_COMA/eegkoma/analysis_results/patient_history.csv")

# Пороги для предупреждений (основаны на корреляции с GCS)
# Если признак падает ниже порога - состояние ухудшается
THRESHOLDS = {
    'PermEn': {
        'critical_low': 0.15,    # Очень низкая энтропия = критичное состояние
        'warning_low': 0.30,     # Низкая энтропия = требует внимания
        'normal_range': (0.30, 0.80)
    },
    'MSPE': {
        'critical_low': 0.50,
        'warning_low': 0.60,
        'normal_range': (0.60, 0.95)
    },
    'delta_log': {
        'critical_low': -11.5,   # Очень низкая мощность delta
        'warning_low': -11.0,
        'normal_range': (-11.0, -9.5)
    },
    'SampEn': {
        'critical_low': 0.10,
        'warning_low': 0.25,
        'normal_range': (0.25, 0.70)
    }
}

# Пороги изменения (если признак падает больше чем на X% - предупреждение)
CHANGE_THRESHOLDS = {
    'PermEn': -0.15,      # Падение на 15%
    'MSPE': -0.10,        # Падение на 10%
    'delta_log': -0.5,    # Падение на 0.5 единиц log
    'SampEn': -0.10       # Падение на 10%
}


class PatientMonitor:
    """Система мониторинга состояния пациента"""
    
    def __init__(self):
        self.patient_history = {}  # История по пациентам
        self.alerts = []           # Список предупреждений
        
    def load_historical_data(self):
        """Загружает исторические данные"""
        if DATA_PATH.exists():
            df = pd.read_csv(DATA_PATH)
            df['datetime'] = pd.to_datetime(df['datetime'])
            
            for patient_id in df['Patient_ID'].unique():
                patient_df = df[df['Patient_ID'] == patient_id].sort_values('datetime')
                self.patient_history[patient_id] = patient_df.to_dict('records')
            
            print(f"[OK] Загружена история для {len(self.patient_history)} пациентов")
            return True
        return False
    
    def get_patient_baseline(self, patient_id):
        """Получает базовые показатели пациента (среднее по истории)"""
        if patient_id not in self.patient_history:
            return None
        
        history = self.patient_history[patient_id]
        if len(history) == 0:
            return None
        
        baseline = {}
        for key in ['PermEn', 'MSPE', 'delta_log', 'SampEn', 'ApEn', 'FuzzEn']:
            values = [h.get(key) for h in history if h.get(key) is not None]
            if values:
                baseline[key] = np.mean(values)
        
        # Последний GCS
        baseline['last_GCS'] = history[-1].get('Total', None)
        baseline['last_datetime'] = history[-1].get('datetime', None)
        
        return baseline
    
    def analyze_record(self, patient_id, new_record):
        """
        Анализирует новую запись и выдает предупреждения
        
        new_record: dict с ключами:
            - PermEn, MSPE, delta_log, SampEn и др.
            - datetime
        """
        alerts = []
        status = "OK"
        
        baseline = self.get_patient_baseline(patient_id)
        
        print(f"\n{'='*60}")
        print(f"АНАЛИЗ ЗАПИСИ: {patient_id}")
        print(f"Время: {new_record.get('datetime', 'N/A')}")
        print(f"{'='*60}")
        
        # 1. Проверка абсолютных порогов
        print("\n1. ПРОВЕРКА АБСОЛЮТНЫХ ПОРОГОВ:")
        for feature, thresholds in THRESHOLDS.items():
            value = new_record.get(feature)
            if value is None:
                continue
            
            if value < thresholds['critical_low']:
                alert = {
                    'type': 'CRITICAL',
                    'feature': feature,
                    'value': value,
                    'threshold': thresholds['critical_low'],
                    'message': f"{feature} КРИТИЧЕСКИ НИЗКИЙ: {value:.4f} < {thresholds['critical_low']}"
                }
                alerts.append(alert)
                status = "CRITICAL"
                print(f"   [!!!] {alert['message']}")
                
            elif value < thresholds['warning_low']:
                alert = {
                    'type': 'WARNING',
                    'feature': feature,
                    'value': value,
                    'threshold': thresholds['warning_low'],
                    'message': f"{feature} низкий: {value:.4f} < {thresholds['warning_low']}"
                }
                alerts.append(alert)
                if status != "CRITICAL":
                    status = "WARNING"
                print(f"   [!] {alert['message']}")
            else:
                print(f"   [OK] {feature}: {value:.4f} (норма)")
        
        # 2. Проверка изменения относительно базовых показателей
        if baseline:
            print(f"\n2. СРАВНЕНИЕ С ИСТОРИЕЙ ПАЦИЕНТА:")
            print(f"   Последний GCS: {baseline.get('last_GCS', 'N/A')}")
            
            for feature, change_threshold in CHANGE_THRESHOLDS.items():
                baseline_value = baseline.get(feature)
                current_value = new_record.get(feature)
                
                if baseline_value is None or current_value is None:
                    continue
                
                change = current_value - baseline_value
                change_percent = (change / abs(baseline_value)) * 100 if baseline_value != 0 else 0
                
                if change < change_threshold:
                    alert = {
                        'type': 'TREND_WARNING',
                        'feature': feature,
                        'baseline': baseline_value,
                        'current': current_value,
                        'change': change,
                        'message': f"{feature} СНИЗИЛСЯ: {baseline_value:.4f} -> {current_value:.4f} ({change:+.4f})"
                    }
                    alerts.append(alert)
                    if status == "OK":
                        status = "TREND_WARNING"
                    print(f"   [!] {alert['message']}")
                else:
                    direction = "+" if change > 0 else ""
                    print(f"   [OK] {feature}: {baseline_value:.4f} -> {current_value:.4f} ({direction}{change:.4f})")
        else:
            print("\n2. История пациента не найдена (первая запись)")
        
        # 3. Предсказание состояния
        print(f"\n3. ОЦЕНКА СОСТОЯНИЯ:")
        predicted_group = self.predict_group(new_record)
        print(f"   Предсказанная группа: {predicted_group}")
        
        # Итоговый статус
        print(f"\n{'='*60}")
        if status == "CRITICAL":
            print("[!!!] СТАТУС: КРИТИЧЕСКИЙ - ТРЕБУЕТСЯ СРОЧНОЕ ВМЕШАТЕЛЬСТВО!")
        elif status == "WARNING":
            print("[!] СТАТУС: ПРЕДУПРЕЖДЕНИЕ - ТРЕБУЕТСЯ ВНИМАНИЕ")
        elif status == "TREND_WARNING":
            print("[!] СТАТУС: УХУДШЕНИЕ ПОКАЗАТЕЛЕЙ - НАБЛЮДЕНИЕ")
        else:
            print("[OK] СТАТУС: НОРМА")
        print(f"{'='*60}")
        
        return {
            'status': status,
            'alerts': alerts,
            'predicted_group': predicted_group,
            'patient_id': patient_id
        }
    
    def predict_group(self, record):
        """Предсказывает группу состояния по признакам"""
        permen = record.get('PermEn', 0.5)
        mspe = record.get('MSPE', 0.7)
        delta_log = record.get('delta_log', -10.5)
        
        # Простые правила на основе корреляций
        score = 0
        
        # PermEn (корреляция 0.67)
        if permen < 0.2:
            score -= 2
        elif permen < 0.4:
            score -= 1
        elif permen > 0.6:
            score += 1
        
        # MSPE (корреляция 0.64)
        if mspe < 0.6:
            score -= 2
        elif mspe < 0.7:
            score -= 1
        elif mspe > 0.8:
            score += 1
        
        # delta_log (корреляция 0.65)
        if delta_log < -11.5:
            score -= 2
        elif delta_log < -11:
            score -= 1
        elif delta_log > -10.5:
            score += 1
        
        if score <= -3:
            return "Critical (GCS 3-4)"
        elif score <= 0:
            return "Moderate (GCS 5-10)"
        else:
            return "Stable (GCS 11-15)"
    
    def add_to_history(self, patient_id, record):
        """Добавляет запись в историю пациента"""
        if patient_id not in self.patient_history:
            self.patient_history[patient_id] = []
        
        self.patient_history[patient_id].append(record)
        print(f"[OK] Запись добавлена в историю {patient_id}")
    
    def get_patient_summary(self, patient_id):
        """Получает сводку по пациенту"""
        if patient_id not in self.patient_history:
            return None
        
        history = self.patient_history[patient_id]
        
        print(f"\n{'='*60}")
        print(f"СВОДКА ПО ПАЦИЕНТУ: {patient_id}")
        print(f"{'='*60}")
        print(f"Всего записей: {len(history)}")
        
        if len(history) > 0:
            gcs_values = [h.get('Total') for h in history if h.get('Total')]
            if gcs_values:
                print(f"GCS: min={min(gcs_values)}, max={max(gcs_values)}, последний={gcs_values[-1]}")
            
            print(f"\nИстория записей:")
            for i, h in enumerate(history):
                dt = h.get('datetime', 'N/A')
                gcs = h.get('Total', 'N/A')
                permen = h.get('PermEn', 'N/A')
                if isinstance(permen, float):
                    permen = f"{permen:.4f}"
                print(f"  {i+1}. {dt} | GCS: {gcs} | PermEn: {permen}")


def simulate_monitoring():
    """Симуляция работы системы мониторинга"""
    
    print("\n" + "="*70)
    print("  СИМУЛЯЦИЯ СИСТЕМЫ МОНИТОРИНГА")
    print("="*70)
    
    monitor = PatientMonitor()
    monitor.load_historical_data()
    
    # Показываем сводку по всем пациентам
    print("\n" + "-"*70)
    print("ТЕКУЩИЕ ПАЦИЕНТЫ В СИСТЕМЕ:")
    print("-"*70)
    
    for patient_id in list(monitor.patient_history.keys())[:5]:  # Первые 5
        monitor.get_patient_summary(patient_id)
    
    # Симулируем получение новой записи
    print("\n" + "="*70)
    print("СИМУЛЯЦИЯ: ПОЛУЧЕНА НОВАЯ ЗАПИСЬ")
    print("="*70)
    
    # Пример 1: Нормальная запись
    new_record_normal = {
        'datetime': datetime.now(),
        'PermEn': 0.65,
        'MSPE': 0.75,
        'delta_log': -10.5,
        'SampEn': 0.45,
        'ApEn': 0.50,
        'FuzzEn': 0.40
    }
    
    print("\n--- Пример 1: Нормальные показатели ---")
    result1 = monitor.analyze_record("Patient_09", new_record_normal)
    
    # Пример 2: Тревожная запись
    new_record_warning = {
        'datetime': datetime.now(),
        'PermEn': 0.25,
        'MSPE': 0.55,
        'delta_log': -11.2,
        'SampEn': 0.20,
        'ApEn': 0.22,
        'FuzzEn': 0.18
    }
    
    print("\n--- Пример 2: Тревожные показатели ---")
    result2 = monitor.analyze_record("Patient_10", new_record_warning)
    
    # Пример 3: Критическая запись
    new_record_critical = {
        'datetime': datetime.now(),
        'PermEn': 0.10,
        'MSPE': 0.45,
        'delta_log': -12.0,
        'SampEn': 0.08,
        'ApEn': 0.10,
        'FuzzEn': 0.08
    }
    
    print("\n--- Пример 3: Критические показатели ---")
    result3 = monitor.analyze_record("Patient_05", new_record_critical)
    
    # Итоговая статистика
    print("\n" + "="*70)
    print("ИТОГОВАЯ СТАТИСТИКА СИМУЛЯЦИИ")
    print("="*70)
    
    results = [result1, result2, result3]
    for r in results:
        status_icon = {
            'OK': '[OK]',
            'WARNING': '[!]',
            'TREND_WARNING': '[~]',
            'CRITICAL': '[!!!]'
        }.get(r['status'], '[?]')
        
        print(f"  {r['patient_id']}: {status_icon} {r['status']} -> {r['predicted_group']}")


def create_monitoring_dashboard():
    """Создает простой дашборд для мониторинга"""
    
    print("\n" + "="*70)
    print("  ДАШБОРД МОНИТОРИНГА")
    print("="*70)
    
    monitor = PatientMonitor()
    monitor.load_historical_data()
    
    # Анализируем последние записи всех пациентов
    print("\nТЕКУЩЕЕ СОСТОЯНИЕ ПАЦИЕНТОВ:")
    print("-"*70)
    print(f"{'Patient':<15} {'Last GCS':<10} {'PermEn':<10} {'Status':<15} {'Group':<20}")
    print("-"*70)
    
    for patient_id, history in monitor.patient_history.items():
        if len(history) == 0:
            continue
        
        last_record = history[-1]
        gcs = last_record.get('Total', 'N/A')
        permen = last_record.get('PermEn', 0)
        
        # Определяем статус
        if permen < THRESHOLDS['PermEn']['critical_low']:
            status = "CRITICAL"
            status_str = "[!!!] CRITICAL"
        elif permen < THRESHOLDS['PermEn']['warning_low']:
            status = "WARNING"
            status_str = "[!] WARNING"
        else:
            status = "OK"
            status_str = "[OK] Normal"
        
        # Предсказываем группу
        group = monitor.predict_group(last_record)
        
        print(f"{patient_id:<15} {gcs:<10} {permen:<10.4f} {status_str:<15} {group:<20}")
    
    print("-"*70)
    print("\nЛегенда:")
    print("  [!!!] CRITICAL - Требуется срочное вмешательство")
    print("  [!]  WARNING  - Требуется внимание")
    print("  [OK] Normal   - Состояние стабильное")


def main():
    print("\n" + "="*70)
    print("  СИСТЕМА МОНИТОРИНГА СОСТОЯНИЯ ПАЦИЕНТОВ")
    print("="*70)
    print("""
Функции системы:
1. Отслеживание показателей ЭЭГ в реальном времени
2. Сравнение с историей пациента
3. Выдача предупреждений при ухудшении
4. Предсказание группы состояния

Пороги основаны на корреляции признаков с GCS:
  - PermEn: 0.67 (лучший предиктор)
  - MSPE: 0.64
  - delta_log: 0.65
""")
    
    # Запускаем дашборд
    create_monitoring_dashboard()
    
    # Запускаем симуляцию
    simulate_monitoring()
    
    print("\n" + "="*70)
    print("КАК ИСПОЛЬЗОВАТЬ В РЕАЛЬНОМ ВРЕМЕНИ:")
    print("="*70)
    print("""
1. Получить новую запись ЭЭГ
2. Обработать через process_eeg_multi_channel_fast.py
3. Передать признаки в MonitoringSystem.analyze_record()
4. Получить статус и предупреждения

Пример кода:
```python
from monitoring_system import PatientMonitor

monitor = PatientMonitor()
monitor.load_historical_data()

# Новая запись от устройства ЭЭГ
new_record = {
    'PermEn': 0.45,
    'MSPE': 0.68,
    'delta_log': -10.8,
    'SampEn': 0.35,
    ...
}

result = monitor.analyze_record("Patient_XX", new_record)

if result['status'] == 'CRITICAL':
    send_alert_to_medical_staff()
```
""")


if __name__ == "__main__":
    main()
