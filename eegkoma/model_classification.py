"""
Классификация состояния на 3 группы:
- Критичное (GCS 3-4)
- Среднее (GCS 5-10)
- Стабильное (GCS 11-15)

+ Мультимасштабная перестановочная энтропия (MSPE)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import LeaveOneOut, cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Путь к данным
DATA_PATH = Path("E:/EGG_COMA/eegkoma/analysis_results/eeg_gcs_analysis_MULTI_CHANNEL_FAST.csv")


def gcs_to_group(gcs):
    """Преобразует GCS в группу состояния"""
    if gcs <= 4:
        return "Critical"  # Критичное (3-4)
    elif gcs <= 10:
        return "Moderate"  # Среднее (5-10)
    else:
        return "Stable"    # Стабильное (11-15)


def main():
    print("="*70)
    print("КЛАССИФИКАЦИЯ СОСТОЯНИЯ НА 3 ГРУППЫ")
    print("="*70)
    print("""
Группы:
  - Critical (Критичное): GCS 3-4
  - Moderate (Среднее):   GCS 5-10  
  - Stable (Стабильное):  GCS 11-15
""")
    
    # Загружаем данные
    df = pd.read_csv(DATA_PATH)
    print(f"Загружено записей: {len(df)}")
    
    # Создаем группы
    df['Group'] = df['Total'].apply(gcs_to_group)
    
    print("\nРаспределение по группам:")
    for group in ['Critical', 'Moderate', 'Stable']:
        count = (df['Group'] == group).sum()
        gcs_values = df[df['Group'] == group]['Total'].unique()
        print(f"  {group}: {count} записей (GCS: {sorted(gcs_values)})")
    
    # Признаки - отбираем только лучшие (корреляция > 0.5)
    # PermEn: 0.67, delta_log: 0.65, MSPE: 0.64, theta_log: 0.51, alpha_log: 0.51
    feature_cols_best = ['delta_log', 'theta_log', 'alpha_log', 'PermEn', 'MSPE']
    feature_cols_extended = ['delta_log', 'theta_log', 'alpha_log', 'beta_log', 
                            'SampEn', 'ApEn', 'FuzzEn', 'PermEn', 'MSPE']
    feature_cols_log = ['delta_log', 'theta_log', 'alpha_log', 'beta_log', 'SampEn', 'ApEn', 'FuzzEn']
    feature_cols_abs = ['delta', 'theta', 'alpha', 'beta', 'SampEn', 'ApEn', 'FuzzEn']
    
    if all(col in df.columns for col in feature_cols_best):
        feature_cols = feature_cols_best
        print("\nИспользуем ЛУЧШИЕ признаки (корреляция > 0.5)")
        print(f"Признаки: {feature_cols}")
    elif all(col in df.columns for col in feature_cols_extended):
        feature_cols = feature_cols_extended
        print("\nИспользуем РАСШИРЕННЫЙ набор признаков (с MSPE, PermEn)")
    elif all(col in df.columns for col in feature_cols_log):
        feature_cols = feature_cols_log
        print("\nИспользуем LOG-трансформированные признаки")
    else:
        feature_cols = feature_cols_abs
        print("\nИспользуем абсолютные признаки")
    
    X = df[feature_cols].values
    y = df['Group'].values
    
    # Кодируем метки
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    class_names = le.classes_
    
    print(f"\nКлассы: {list(class_names)}")
    
    # Нормализация
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Модели для сравнения
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=50, max_depth=2, random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'SVM': SVC(kernel='rbf', probability=True, random_state=42)
    }
    
    print("\n" + "="*70)
    print("РЕЗУЛЬТАТЫ КЛАССИФИКАЦИИ (LOOCV)")
    print("="*70)
    
    results = {}
    best_model = None
    best_acc = 0
    best_predictions = None
    
    loo = LeaveOneOut()
    
    for name, model in models.items():
        # LOOCV предсказания
        y_pred = cross_val_predict(model, X_scaled, y_encoded, cv=loo)
        
        # Метрики
        acc = accuracy_score(y_encoded, y_pred)
        
        results[name] = {
            'accuracy': acc,
            'predictions': y_pred
        }
        
        print(f"\n{name}:")
        print(f"  Accuracy: {acc:.1%}")
        
        if acc > best_acc:
            best_acc = acc
            best_model = name
            best_predictions = y_pred
    
    print("\n" + "="*70)
    print(f"ЛУЧШАЯ МОДЕЛЬ: {best_model}")
    print(f"Accuracy: {best_acc:.1%}")
    print("="*70)
    
    # Confusion Matrix
    print(f"\nМатрица ошибок ({best_model}):")
    cm = confusion_matrix(y_encoded, best_predictions)
    print(f"\n{'':15} Predicted:")
    print(f"{'':15} {class_names[0]:>10} {class_names[1]:>10} {class_names[2]:>10}")
    print("-"*50)
    for i, class_name in enumerate(class_names):
        print(f"Actual {class_name:8} {cm[i,0]:>10} {cm[i,1]:>10} {cm[i,2]:>10}")
    
    # Детальные предсказания
    print(f"\nДетальные предсказания ({best_model}):")
    print(f"{'#':<4} {'Patient_ID':<12} {'GCS':<5} {'Actual':<12} {'Predicted':<12} {'OK'}")
    print("-"*60)
    
    correct = 0
    for i in range(len(y)):
        patient_id = df.iloc[i].get('Patient_ID', f'P{i}')
        gcs = df.iloc[i]['Total']
        actual = class_names[y_encoded[i]]
        predicted = class_names[best_predictions[i]]
        is_correct = "+" if actual == predicted else "X"
        if actual == predicted:
            correct += 1
        print(f"{i+1:<4} {str(patient_id):<12} {gcs:<5} {actual:<12} {predicted:<12} {is_correct}")
    
    print(f"\nПравильно: {correct}/{len(y)} ({correct/len(y):.1%})")
    
    # Визуализация
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Сравнение моделей
    ax1 = axes[0, 0]
    model_names = list(results.keys())
    accuracies = [results[m]['accuracy'] * 100 for m in model_names]
    colors = ['green' if m == best_model else 'steelblue' for m in model_names]
    bars = ax1.barh(model_names, accuracies, color=colors, edgecolor='black')
    ax1.set_xlabel('Accuracy (%)', fontsize=12)
    ax1.set_title('Model Comparison (LOOCV)', fontsize=14)
    ax1.axvline(x=50, color='red', linestyle='--', alpha=0.5, label='Random guess')
    ax1.set_xlim(0, 100)
    for bar, acc in zip(bars, accuracies):
        ax1.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                f'{acc:.1f}%', va='center', fontsize=10)
    ax1.legend()
    
    # 2. Confusion Matrix
    ax2 = axes[0, 1]
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names, ax=ax2)
    ax2.set_xlabel('Predicted', fontsize=12)
    ax2.set_ylabel('Actual', fontsize=12)
    ax2.set_title(f'Confusion Matrix ({best_model})\nAccuracy: {best_acc:.1%}', fontsize=14)
    
    # 3. Распределение признаков по группам
    ax3 = axes[1, 0]
    for group in ['Critical', 'Moderate', 'Stable']:
        group_data = df[df['Group'] == group]
        if 'delta_log' in df.columns:
            ax3.scatter(group_data['delta_log'], group_data['SampEn'], 
                       label=group, s=100, alpha=0.7)
        else:
            ax3.scatter(np.log10(group_data['delta'] + 1e-15), group_data['SampEn'], 
                       label=group, s=100, alpha=0.7)
    ax3.set_xlabel('Delta Power (log)', fontsize=12)
    ax3.set_ylabel('Sample Entropy', fontsize=12)
    ax3.set_title('Feature Distribution by Group', fontsize=14)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. GCS vs Predicted Group
    ax4 = axes[1, 1]
    group_to_num = {'Critical': 1, 'Moderate': 2, 'Stable': 3}
    actual_num = [group_to_num[class_names[y_encoded[i]]] for i in range(len(y))]
    pred_num = [group_to_num[class_names[best_predictions[i]]] for i in range(len(y))]
    
    # Jitter for visibility
    jitter = np.random.uniform(-0.1, 0.1, len(y))
    colors = ['green' if a == p else 'red' for a, p in zip(actual_num, pred_num)]
    ax4.scatter(df['Total'] + jitter, pred_num, c=colors, s=100, alpha=0.7)
    ax4.set_xlabel('Actual GCS', fontsize=12)
    ax4.set_ylabel('Predicted Group', fontsize=12)
    ax4.set_yticks([1, 2, 3])
    ax4.set_yticklabels(['Critical', 'Moderate', 'Stable'])
    ax4.axvline(x=4.5, color='orange', linestyle='--', alpha=0.7)
    ax4.axvline(x=10.5, color='orange', linestyle='--', alpha=0.7)
    ax4.set_title('GCS vs Predicted Group\nGreen=Correct, Red=Wrong', fontsize=14)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = 'E:/EGG_COMA/eegkoma/analysis_results/classification_results.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n[OK] График сохранен: {output_path}")
    plt.show()
    
    # Итоговый вывод
    print("\n" + "="*70)
    print("ИТОГОВЫЙ ВЫВОД")
    print("="*70)
    
    if best_acc >= 0.8:
        quality = "ОТЛИЧНОЕ"
    elif best_acc >= 0.7:
        quality = "ХОРОШЕЕ"
    elif best_acc >= 0.6:
        quality = "ПРИЕМЛЕМОЕ"
    else:
        quality = "ТРЕБУЕТ УЛУЧШЕНИЯ"
    
    print(f"""
Лучшая модель: {best_model}
Качество: {quality}

Результаты классификации (LOOCV):
  - Accuracy: {best_acc:.1%}
  - Правильно классифицировано: {correct}/{len(y)}
  
Преимущества классификации vs регрессии:
  - Более устойчиво к выбросам
  - Проще интерпретировать для врачей
  - Лучше работает на малых данных
  
Клиническое применение:
  - Critical (3-4): СРОЧНАЯ помощь
  - Moderate (5-10): Наблюдение, возможна помощь
  - Stable (11-15): Стабильное состояние
""")


if __name__ == "__main__":
    main()
