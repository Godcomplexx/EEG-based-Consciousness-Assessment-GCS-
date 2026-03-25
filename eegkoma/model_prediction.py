"""
Предсказание ДИНАМИКИ состояния пациента:
- Смотрим на текущую запись ЭЭГ
- Предсказываем: состояние УЛУЧШИТСЯ / УХУДШИТСЯ / СТАБИЛЬНО

Основано на временных рядах записей одного пациента.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Путь к данным
DATA_PATH = Path("E:/EGG_COMA/eegkoma/analysis_results/eeg_gcs_analysis_MULTI_CHANNEL_FAST.csv")


def analyze_patient_dynamics(df):
    """Анализирует динамику состояния для каждого пациента"""
    
    print("="*70)
    print("АНАЛИЗ ВРЕМЕННОЙ ДИНАМИКИ ПАЦИЕНТОВ")
    print("="*70)
    
    # Сортируем по пациенту и времени
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values(['Patient_ID', 'datetime'])
    
    dynamics_data = []
    
    for patient_id in df['Patient_ID'].unique():
        patient_df = df[df['Patient_ID'] == patient_id].sort_values('datetime')
        
        if len(patient_df) < 2:
            continue  # Нужно минимум 2 записи для анализа динамики
        
        print(f"\n{patient_id}:")
        
        for i in range(len(patient_df) - 1):
            current = patient_df.iloc[i]
            next_record = patient_df.iloc[i + 1]
            
            gcs_current = current['Total']
            gcs_next = next_record['Total']
            gcs_change = gcs_next - gcs_current
            
            # Определяем направление изменения
            if gcs_change > 0:
                trend = "IMPROVE"  # Улучшение
                trend_ru = "Улучшение"
            elif gcs_change < 0:
                trend = "WORSEN"   # Ухудшение
                trend_ru = "Ухудшение"
            else:
                trend = "STABLE"   # Стабильно
                trend_ru = "Стабильно"
            
            time_diff = (next_record['datetime'] - current['datetime']).total_seconds() / 60  # минуты
            
            print(f"  {current['datetime'].strftime('%H:%M')} -> {next_record['datetime'].strftime('%H:%M')}: "
                  f"GCS {gcs_current} -> {gcs_next} ({gcs_change:+d}) = {trend_ru} [{time_diff:.0f} мин]")
            
            # Собираем данные для модели
            row = {
                'Patient_ID': patient_id,
                'datetime': current['datetime'],
                'time_diff_min': time_diff,
                'GCS_current': gcs_current,
                'GCS_next': gcs_next,
                'GCS_change': gcs_change,
                'Trend': trend
            }
            
            # Добавляем все признаки текущей записи
            for col in df.columns:
                if col not in ['Patient_ID', 'datetime', 'filename', 'channels_used', 
                              'Eye', 'Verbal', 'Motor', 'Total', 'filtered', 'num_channels']:
                    row[col] = current[col]
            
            dynamics_data.append(row)
    
    return pd.DataFrame(dynamics_data)


def train_prediction_model(dynamics_df):
    """Обучает модель предсказания динамики"""
    
    print("\n" + "="*70)
    print("ОБУЧЕНИЕ МОДЕЛИ ПРЕДСКАЗАНИЯ ДИНАМИКИ")
    print("="*70)
    
    if len(dynamics_df) == 0:
        print("\n[!] Недостаточно данных для обучения модели")
        print("    Нужны пациенты с несколькими записями во времени")
        return None
    
    print(f"\nВсего пар записей: {len(dynamics_df)}")
    
    # Распределение по трендам
    print("\nРаспределение по трендам:")
    for trend in ['IMPROVE', 'STABLE', 'WORSEN']:
        count = (dynamics_df['Trend'] == trend).sum()
        print(f"  {trend}: {count}")
    
    # Признаки для модели
    feature_cols = ['delta_log', 'theta_log', 'alpha_log', 'PermEn', 'MSPE']
    
    # Проверяем наличие признаков
    available_features = [col for col in feature_cols if col in dynamics_df.columns]
    
    if len(available_features) < 3:
        # Используем базовые признаки
        available_features = ['delta', 'theta', 'alpha', 'beta', 'SampEn']
        available_features = [col for col in available_features if col in dynamics_df.columns]
    
    print(f"\nИспользуемые признаки: {available_features}")
    
    # Добавляем текущий GCS как признак
    if 'GCS_current' not in available_features:
        available_features.append('GCS_current')
    
    X = dynamics_df[available_features].values
    y = dynamics_df['Trend'].values
    
    # Кодируем метки
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_
    
    print(f"Классы: {list(class_names)}")
    
    # Нормализация
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Модели
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, max_depth=2, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42)
    }
    
    print("\n" + "="*70)
    print("РЕЗУЛЬТАТЫ (LOOCV)")
    print("="*70)
    
    results = {}
    best_model = None
    best_acc = 0
    best_predictions = None
    
    loo = LeaveOneOut()
    
    for name, model in models.items():
        try:
            y_pred = cross_val_predict(model, X_scaled, y_encoded, cv=loo)
            acc = accuracy_score(y_encoded, y_pred)
            
            results[name] = {
                'accuracy': acc,
                'predictions': y_pred
            }
            
            print(f"\n{name}: Accuracy = {acc:.1%}")
            
            if acc > best_acc:
                best_acc = acc
                best_model = name
                best_predictions = y_pred
        except Exception as e:
            print(f"\n{name}: Ошибка - {e}")
    
    if best_model is None:
        print("\n[!] Не удалось обучить ни одну модель")
        return None
    
    print("\n" + "="*70)
    print(f"ЛУЧШАЯ МОДЕЛЬ: {best_model}")
    print(f"Accuracy: {best_acc:.1%}")
    print("="*70)
    
    # Confusion Matrix
    cm = confusion_matrix(y_encoded, best_predictions)
    
    print(f"\nМатрица ошибок:")
    print(f"{'':15} Predicted:")
    header = " ".join([f"{c:>10}" for c in class_names])
    print(f"{'':15} {header}")
    print("-"*50)
    for i, class_name in enumerate(class_names):
        row = " ".join([f"{cm[i,j]:>10}" for j in range(len(class_names))])
        print(f"Actual {class_name:8} {row}")
    
    # Детальные предсказания
    print(f"\nДетальные предсказания:")
    print(f"{'#':<4} {'Patient':<12} {'GCS':<8} {'Next GCS':<10} {'Actual':<10} {'Predicted':<10} {'OK'}")
    print("-"*70)
    
    correct = 0
    for i in range(len(y)):
        patient = dynamics_df.iloc[i]['Patient_ID']
        gcs = dynamics_df.iloc[i]['GCS_current']
        gcs_next = dynamics_df.iloc[i]['GCS_next']
        actual = class_names[y_encoded[i]]
        predicted = class_names[best_predictions[i]]
        is_correct = "+" if actual == predicted else "X"
        if actual == predicted:
            correct += 1
        print(f"{i+1:<4} {str(patient):<12} {gcs:<8} {gcs_next:<10} {actual:<10} {predicted:<10} {is_correct}")
    
    return {
        'dynamics_df': dynamics_df,
        'best_model': best_model,
        'best_acc': best_acc,
        'best_predictions': best_predictions,
        'class_names': class_names,
        'y_encoded': y_encoded,
        'results': results,
        'features': available_features
    }


def visualize_prediction_results(result):
    """Визуализация результатов предсказания"""
    
    if result is None:
        return
    
    dynamics_df = result['dynamics_df']
    best_model = result['best_model']
    best_acc = result['best_acc']
    best_predictions = result['best_predictions']
    class_names = result['class_names']
    y_encoded = result['y_encoded']
    results = result['results']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Сравнение моделей
    ax1 = axes[0, 0]
    model_names = list(results.keys())
    accuracies = [results[m]['accuracy'] * 100 for m in model_names]
    colors = ['green' if m == best_model else 'steelblue' for m in model_names]
    bars = ax1.barh(model_names, accuracies, color=colors, edgecolor='black')
    ax1.set_xlabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Model Comparison for Trend Prediction', fontsize=14)
    ax1.axvline(x=33.3, color='red', linestyle='--', alpha=0.5, label='Random (3 classes)')
    ax1.set_xlim(0, 100)
    for bar, acc in zip(bars, accuracies):
        ax1.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                f'{acc:.1f}%', va='center', fontsize=10)
    ax1.legend()
    
    # 2. Confusion Matrix
    ax2 = axes[0, 1]
    cm = confusion_matrix(y_encoded, best_predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax2)
    ax2.set_xlabel('Predicted Trend', fontsize=12)
    ax2.set_ylabel('Actual Trend', fontsize=12)
    ax2.set_title(f'Confusion Matrix ({best_model})\nAccuracy: {best_acc:.1%}', fontsize=14)
    
    # 3. GCS Current vs Change
    ax3 = axes[1, 0]
    colors_map = {'IMPROVE': 'green', 'STABLE': 'blue', 'WORSEN': 'red'}
    for trend in ['IMPROVE', 'STABLE', 'WORSEN']:
        mask = dynamics_df['Trend'] == trend
        ax3.scatter(dynamics_df[mask]['GCS_current'], 
                   dynamics_df[mask]['GCS_change'],
                   label=trend, s=100, alpha=0.7, c=colors_map[trend])
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax3.set_xlabel('Current GCS', fontsize=12)
    ax3.set_ylabel('GCS Change (Next - Current)', fontsize=12)
    ax3.set_title('GCS Dynamics', fontsize=14)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Prediction accuracy by trend
    ax4 = axes[1, 1]
    trend_acc = {}
    for i, trend in enumerate(class_names):
        mask = y_encoded == i
        if mask.sum() > 0:
            correct = (best_predictions[mask] == y_encoded[mask]).sum()
            trend_acc[trend] = correct / mask.sum() * 100
    
    bars = ax4.bar(trend_acc.keys(), trend_acc.values(), 
                   color=[colors_map.get(t, 'gray') for t in trend_acc.keys()],
                   edgecolor='black')
    ax4.set_ylabel('Accuracy (%)', fontsize=12)
    ax4.set_title('Prediction Accuracy by Trend', fontsize=14)
    ax4.set_ylim(0, 100)
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=10)
    ax4.axhline(y=33.3, color='red', linestyle='--', alpha=0.5, label='Random')
    ax4.legend()
    
    plt.tight_layout()
    output_path = 'E:/EGG_COMA/eegkoma/analysis_results/prediction_results.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n[OK] График сохранен: {output_path}")
    plt.show()


def analyze_predictive_features(dynamics_df):
    """Анализирует, какие признаки лучше предсказывают изменение состояния"""
    
    print("\n" + "="*70)
    print("АНАЛИЗ ПРЕДИКТИВНЫХ ПРИЗНАКОВ")
    print("="*70)
    
    feature_cols = ['delta_log', 'theta_log', 'alpha_log', 'beta_log', 
                    'SampEn', 'ApEn', 'FuzzEn', 'PermEn', 'MSPE', 'GCS_current']
    
    print("\nКорреляция признаков с изменением GCS:")
    print(f"{'Признак':<15} {'Корреляция':<12} {'Значимость'}")
    print("-"*45)
    
    correlations = {}
    for col in feature_cols:
        if col in dynamics_df.columns:
            corr = dynamics_df[col].corr(dynamics_df['GCS_change'])
            correlations[col] = corr
            
            if abs(corr) > 0.5:
                sig = "СИЛЬНАЯ"
            elif abs(corr) > 0.3:
                sig = "СРЕДНЯЯ"
            else:
                sig = "СЛАБАЯ"
            
            print(f"{col:<15} {corr:>+.4f}      {sig}")
    
    # Лучшие признаки для предсказания направления
    print("\n" + "-"*45)
    print("Лучшие признаки для предсказания тренда:")
    sorted_corr = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    for i, (feat, corr) in enumerate(sorted_corr[:5], 1):
        print(f"  {i}. {feat}: {corr:+.4f}")
    
    return correlations


def main():
    print("\n" + "="*70)
    print("  ПРЕДСКАЗАНИЕ ДИНАМИКИ СОСТОЯНИЯ ПАЦИЕНТА")
    print("="*70)
    print("""
Задача: По текущей записи ЭЭГ предсказать,
        как изменится состояние пациента:
        
        IMPROVE  - GCS увеличится (улучшение)
        STABLE   - GCS не изменится
        WORSEN   - GCS уменьшится (ухудшение)
""")
    
    # Загружаем данные
    df = pd.read_csv(DATA_PATH)
    print(f"Загружено записей: {len(df)}")
    print(f"Уникальных пациентов: {df['Patient_ID'].nunique()}")
    
    # Анализируем динамику
    dynamics_df = analyze_patient_dynamics(df)
    
    if len(dynamics_df) == 0:
        print("\n" + "="*70)
        print("[!] НЕДОСТАТОЧНО ДАННЫХ")
        print("="*70)
        print("""
Для предсказания динамики нужны пациенты с НЕСКОЛЬКИМИ записями.

Текущее состояние данных:
""")
        for patient_id in df['Patient_ID'].unique():
            count = (df['Patient_ID'] == patient_id).sum()
            print(f"  {patient_id}: {count} записей")
        
        print("""
Рекомендации:
1. Собрать больше последовательных записей для каждого пациента
2. Минимум 2-3 записи на пациента с интервалом во времени
""")
        return
    
    # Анализ предиктивных признаков
    correlations = analyze_predictive_features(dynamics_df)
    
    # Обучение модели
    result = train_prediction_model(dynamics_df)
    
    if result:
        # Визуализация
        visualize_prediction_results(result)
        
        # Итоговый вывод
        print("\n" + "="*70)
        print("ИТОГОВЫЙ ВЫВОД")
        print("="*70)
        print(f"""
Модель предсказания динамики состояния:

Лучшая модель: {result['best_model']}
Accuracy: {result['best_acc']:.1%}

Используемые признаки: {result['features']}

Интерпретация:
  - IMPROVE: состояние пациента улучшится
  - STABLE: состояние останется стабильным
  - WORSEN: состояние ухудшится

Клиническое применение:
  - При предсказании WORSEN: усилить мониторинг
  - При предсказании STABLE: продолжить текущую терапию
  - При предсказании IMPROVE: текущая терапия эффективна

Ограничения:
  - Мало данных с временными рядами
  - Нужны последовательные записи одного пациента
""")


if __name__ == "__main__":
    main()
