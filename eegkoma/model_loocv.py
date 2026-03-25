"""
Модель с Leave-One-Out Cross-Validation
Лучше подходит для малых данных (21 запись)
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Путь к данным
DATA_PATH = Path("E:/EGG_COMA/eegkoma/analysis_results/eeg_gcs_analysis_MULTI_CHANNEL_FAST.csv")


def main():
    print("="*60)
    print("МОДЕЛЬ С LEAVE-ONE-OUT CROSS-VALIDATION")
    print("="*60)
    print("""
Метод LOOCV:
- Каждая запись по очереди становится тестовой
- Модель обучается на остальных 20 записях
- Повторяется 21 раз (для каждой записи)
- Результат: предсказание для КАЖДОЙ записи
""")
    
    # Загружаем данные
    df = pd.read_csv(DATA_PATH)
    print(f"Загружено записей: {len(df)}")
    
    # Признаки и целевая переменная
    # Используем LOG-трансформированные спектральные признаки (лучшая корреляция!)
    feature_cols_log = ['delta_log', 'theta_log', 'alpha_log', 'beta_log', 'SampEn', 'ApEn', 'FuzzEn']
    feature_cols_abs = ['delta', 'theta', 'alpha', 'beta', 'SampEn', 'ApEn', 'FuzzEn']
    
    # Проверяем наличие log-признаков
    if all(col in df.columns for col in feature_cols_log):
        feature_cols = feature_cols_log
        print("Используем LOG-трансформированные признаки")
    else:
        feature_cols = feature_cols_abs
        print("Используем абсолютные признаки (log не найдены)")
    
    X = df[feature_cols].values
    y = df['Total'].values
    
    # Нормализация
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Разные модели для сравнения
    models = {
        'Ridge Regression': Ridge(alpha=1.0),
        'Random Forest': RandomForestRegressor(n_estimators=50, max_depth=3, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=50, max_depth=2, random_state=42),
        'SVR': SVR(kernel='rbf', C=1.0)
    }
    
    print("\n" + "="*60)
    print("РЕЗУЛЬТАТЫ РАЗНЫХ МОДЕЛЕЙ (LOOCV)")
    print("="*60)
    
    results = {}
    best_model = None
    best_mae = float('inf')
    best_predictions = None
    
    loo = LeaveOneOut()
    
    for name, model in models.items():
        # LOOCV предсказания
        y_pred = cross_val_predict(model, X_scaled, y, cv=loo)
        
        # Метрики
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        corr = np.corrcoef(y, y_pred)[0, 1]
        
        results[name] = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'Correlation': corr,
            'predictions': y_pred
        }
        
        print(f"\n{name}:")
        print(f"  MAE: {mae:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  R2: {r2:.3f}")
        print(f"  Корреляция: {corr:.3f}")
        
        if mae < best_mae:
            best_mae = mae
            best_model = name
            best_predictions = y_pred
    
    print("\n" + "="*60)
    print(f"ЛУЧШАЯ МОДЕЛЬ: {best_model}")
    print(f"MAE: {best_mae:.2f}")
    print("="*60)
    
    # Детальные предсказания лучшей модели
    print(f"\nДетальные предсказания ({best_model}):")
    print(f"{'#':<4} {'Patient_ID':<12} {'Реальный GCS':<14} {'Предсказанный':<14} {'Ошибка':<10}")
    print("-"*60)
    
    for i in range(len(y)):
        patient_id = df.iloc[i].get('Patient_ID', f'P{i}')
        error = y[i] - best_predictions[i]
        marker = "[!]" if abs(error) > 3 else ""
        print(f"{i+1:<4} {str(patient_id):<12} {y[i]:<14} {best_predictions[i]:<14.1f} {error:>+6.1f} {marker}")
    
    # Визуализация
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Сравнение моделей
    ax1 = axes[0, 0]
    model_names = list(results.keys())
    maes = [results[m]['MAE'] for m in model_names]
    colors = ['green' if m == best_model else 'steelblue' for m in model_names]
    ax1.barh(model_names, maes, color=colors, edgecolor='black')
    ax1.set_xlabel('MAE (Mean Absolute Error)', fontsize=12)
    ax1.set_title('Сравнение моделей (LOOCV)\nМеньше = лучше', fontsize=14)
    ax1.axvline(x=2, color='red', linestyle='--', label='Хороший порог')
    ax1.legend()
    
    # 2. Реальный vs Предсказанный (лучшая модель)
    ax2 = axes[0, 1]
    ax2.scatter(y, best_predictions, s=100, c='steelblue', edgecolors='white', alpha=0.8)
    ax2.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Идеальное')
    ax2.set_xlabel('Реальный GCS', fontsize=12)
    ax2.set_ylabel('Предсказанный GCS', fontsize=12)
    corr = results[best_model]['Correlation']
    ax2.set_title(f'{best_model}\nКорреляция: {corr:.3f}', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Ошибки по GCS
    ax3 = axes[1, 0]
    errors = y - best_predictions
    for gcs in sorted(set(y)):
        gcs_errors = [errors[i] for i in range(len(y)) if y[i] == gcs]
        ax3.scatter([gcs]*len(gcs_errors), gcs_errors, s=100, alpha=0.7)
    ax3.axhline(y=0, color='red', linestyle='--')
    ax3.axhline(y=2, color='orange', linestyle=':', alpha=0.7)
    ax3.axhline(y=-2, color='orange', linestyle=':', alpha=0.7)
    ax3.set_xlabel('Реальный GCS', fontsize=12)
    ax3.set_ylabel('Ошибка предсказания', fontsize=12)
    ax3.set_title('Ошибки по уровням GCS', fontsize=14)
    ax3.grid(True, alpha=0.3)
    
    # 4. Распределение ошибок
    ax4 = axes[1, 1]
    ax4.hist(errors, bins=10, edgecolor='black', alpha=0.7, color='coral')
    ax4.axvline(x=0, color='red', linestyle='--', lw=2)
    ax4.set_xlabel('Ошибка предсказания', fontsize=12)
    ax4.set_ylabel('Частота', fontsize=12)
    ax4.set_title(f'Распределение ошибок\nMAE: {best_mae:.2f}', fontsize=14)
    
    plt.tight_layout()
    output_path = 'E:/EGG_COMA/eegkoma/analysis_results/model_loocv_results.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n[OK] График сохранен: {output_path}")
    plt.show()
    
    # Итоговый вывод
    print("\n" + "="*60)
    print("ИТОГОВЫЙ ВЫВОД")
    print("="*60)
    
    if best_mae < 2:
        quality = "ХОРОШЕЕ"
        recommendation = "Модель может использоваться для оценки GCS"
    elif best_mae < 3:
        quality = "ПРИЕМЛЕМОЕ"
        recommendation = "Модель полезна для мониторинга трендов"
    else:
        quality = "ТРЕБУЕТ УЛУЧШЕНИЯ"
        recommendation = "Нужно больше данных для надежного предсказания"
    
    print(f"""
Лучшая модель: {best_model}
Качество: {quality}

Метрики (LOOCV - надежная оценка):
  - MAE: {best_mae:.2f} баллов GCS
  - Корреляция: {results[best_model]['Correlation']:.3f}

Рекомендация: {recommendation}

Преимущество LOOCV:
  - Каждая запись тестируется отдельно
  - Нет проблемы с "невиденными" значениями GCS
  - Более честная оценка для малых данных
""")


if __name__ == "__main__":
    main()
