"""
Детальный анализ данных ЭЭГ
- Корреляции по группам (Critical, Moderate, Stable)
- Корреляции раздельно по признакам
- Статистика по пациентам
- Визуализация распределений
"""
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Путь к данным
DATA_PATH = Path("E:/EGG_COMA/eegkoma/analysis_results/eeg_gcs_analysis_MULTI_CHANNEL_FAST.csv")
OUTPUT_DIR = Path("E:/EGG_COMA/eegkoma/analysis_results")


def gcs_to_group(gcs):
    """Преобразует GCS в группу состояния"""
    if gcs <= 4:
        return "Critical"  # Критичное (3-4)
    elif gcs <= 10:
        return "Moderate"  # Среднее (5-10)
    else:
        return "Stable"    # Стабильное (11-15)


def calculate_correlations(df, feature_cols, target='Total'):
    """Вычисляет корреляции Спирмена и Пирсона"""
    results = []
    for col in feature_cols:
        if col in df.columns:
            # Spearman (ранговая)
            spearman_r, spearman_p = spearmanr(df[col], df[target])
            # Pearson (линейная)
            pearson_r, pearson_p = pearsonr(df[col], df[target])
            
            results.append({
                'Feature': col,
                'Spearman_r': spearman_r,
                'Spearman_p': spearman_p,
                'Pearson_r': pearson_r,
                'Pearson_p': pearson_p,
                'Significant_Spearman': '***' if spearman_p < 0.001 else ('**' if spearman_p < 0.01 else ('*' if spearman_p < 0.05 else ''))
            })
    return pd.DataFrame(results)


def main():
    print("="*80)
    print("ДЕТАЛЬНЫЙ АНАЛИЗ ДАННЫХ ЭЭГ")
    print("="*80)
    
    # Загружаем данные
    df = pd.read_csv(DATA_PATH)
    print(f"\n[DATA] Загружено записей: {len(df)}")
    print(f"[DATA] Уникальных пациентов: {df['Patient_ID'].nunique()}")
    
    # Создаем группы
    df['Group'] = df['Total'].apply(gcs_to_group)
    
    # ============================================================
    # 1. ОБЩАЯ СТАТИСТИКА
    # ============================================================
    print("\n" + "="*80)
    print("1. ОБЩАЯ СТАТИСТИКА ПО ДАННЫМ")
    print("="*80)
    
    print("\n[+] Распределение по GCS:")
    gcs_dist = df.groupby('Total').agg({
        'Patient_ID': ['count', lambda x: ', '.join(sorted(set(x)))]
    })
    gcs_dist.columns = ['Записей', 'Пациенты']
    print(gcs_dist.to_string())
    
    print("\n[+] Распределение по группам:")
    print("-"*60)
    for group in ['Critical', 'Moderate', 'Stable']:
        count = (df['Group'] == group).sum()
        pct = count / len(df) * 100
        gcs_values = sorted(df[df['Group'] == group]['Total'].unique())
        patients = sorted(df[df['Group'] == group]['Patient_ID'].unique())
        print(f"\n  {group}:")
        print(f"    Записей: {count} ({pct:.1f}%)")
        print(f"    GCS: {gcs_values}")
        print(f"    Пациенты: {patients}")
    
    # ============================================================
    # 2. СТАТИСТИКА ПО ПАЦИЕНТАМ
    # ============================================================
    print("\n" + "="*80)
    print("2. СТАТИСТИКА ПО ПАЦИЕНТАМ")
    print("="*80)
    
    patient_stats = df.groupby('Patient_ID').agg({
        'Total': ['count', 'mean', 'min', 'max', lambda x: x.max() - x.min()],
        'PermEn': 'mean',
        'MSPE': 'mean',
        'delta_log': 'mean'
    })
    patient_stats.columns = ['Записей', 'Средний_GCS', 'Мин_GCS', 'Макс_GCS', 'Изменение_GCS', 
                             'Среднее_PermEn', 'Среднее_MSPE', 'Среднее_delta_log']
    patient_stats = patient_stats.sort_values('Средний_GCS')
    
    print("\n[*] Таблица пациентов:")
    print(patient_stats.round(3).to_string())
    
    # Пациенты с изменением GCS
    patients_with_change = patient_stats[patient_stats['Изменение_GCS'] > 0]
    if len(patients_with_change) > 0:
        print(f"\n[+] Пациенты с изменением GCS ({len(patients_with_change)}):")
        for patient in patients_with_change.index:
            change = patients_with_change.loc[patient, 'Изменение_GCS']
            min_gcs = patients_with_change.loc[patient, 'Мин_GCS']
            max_gcs = patients_with_change.loc[patient, 'Макс_GCS']
            print(f"    {patient}: GCS {min_gcs:.0f} -> {max_gcs:.0f} (изменение: {change:.0f})")
    
    # ============================================================
    # 3. КОРРЕЛЯЦИИ ПРИЗНАКОВ С GCS
    # ============================================================
    print("\n" + "="*80)
    print("3. КОРРЕЛЯЦИИ ПРИЗНАКОВ С GCS (ВСЕ ДАННЫЕ)")
    print("="*80)
    
    # Признаки для анализа
    feature_cols = ['delta', 'theta', 'alpha', 'beta',
                    'delta_log', 'theta_log', 'alpha_log', 'beta_log',
                    'delta_rel', 'theta_rel', 'alpha_rel', 'beta_rel',
                    'SampEn', 'ApEn', 'FuzzEn', 'PermEn', 'SpecEn', 'MSPE']
    
    corr_all = calculate_correlations(df, feature_cols)
    corr_all = corr_all.sort_values('Spearman_r', key=abs, ascending=False)
    
    print("\n[*] Корреляции Спирмена (ранговые) - отсортировано по |r|:")
    print("-"*70)
    print(f"{'Признак':<15} {'r':<10} {'p-value':<12} {'Значимость':<12} {'Интерпретация'}")
    print("-"*70)
    
    for _, row in corr_all.iterrows():
        r = row['Spearman_r']
        p = row['Spearman_p']
        sig = row['Significant_Spearman']
        
        if abs(r) > 0.6:
            interp = "ОЧЕНЬ СИЛЬНАЯ"
        elif abs(r) > 0.4:
            interp = "СИЛЬНАЯ"
        elif abs(r) > 0.3:
            interp = "СРЕДНЯЯ"
        elif abs(r) > 0.2:
            interp = "СЛАБАЯ"
        else:
            interp = "ОЧЕНЬ СЛАБАЯ"
        
        print(f"{row['Feature']:<15} {r:>+.4f}   {p:<12.4e} {sig:<12} {interp}")
    
    # ============================================================
    # 4. КОРРЕЛЯЦИИ ПО ГРУППАМ
    # ============================================================
    print("\n" + "="*80)
    print("4. КОРРЕЛЯЦИИ ПО ГРУППАМ (Внутригрупповые)")
    print("="*80)
    
    best_features = ['PermEn', 'MSPE', 'delta_log', 'theta_log', 'alpha_log', 'SampEn']
    
    for group in ['Critical', 'Moderate', 'Stable']:
        df_group = df[df['Group'] == group]
        n = len(df_group)
        
        print(f"\n[*] {group} (n={n}):")
        print("-"*50)
        
        if n >= 3:  # Минимум 3 точки для корреляции
            for feat in best_features:
                if feat in df_group.columns and df_group[feat].std() > 0:
                    r, p = spearmanr(df_group[feat], df_group['Total'])
                    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
                    print(f"    {feat:<12}: r={r:>+.4f}  p={p:.4f} {sig}")
                else:
                    print(f"    {feat:<12}: недостаточно вариации")
        else:
            print(f"    Недостаточно данных (n={n}, нужно >= 3)")
        
        # Статистика признаков в группе
        print(f"\n    Средние значения признаков в группе {group}:")
        for feat in best_features:
            if feat in df_group.columns:
                mean_val = df_group[feat].mean()
                std_val = df_group[feat].std()
                print(f"      {feat:<12}: {mean_val:.4f} ± {std_val:.4f}")
    
    # ============================================================
    # 5. СРАВНЕНИЕ ГРУПП (ANOVA / Kruskal-Wallis)
    # ============================================================
    print("\n" + "="*80)
    print("5. СРАВНЕНИЕ ГРУПП (Kruskal-Wallis тест)")
    print("="*80)
    
    print("\n[*] Различаются ли признаки между группами?")
    print("-"*70)
    print(f"{'Признак':<15} {'H-статистика':<15} {'p-value':<15} {'Значимо?'}")
    print("-"*70)
    
    groups_data = [df[df['Group'] == g] for g in ['Critical', 'Moderate', 'Stable']]
    
    kw_results = []
    for feat in best_features:
        if all(feat in g.columns for g in groups_data):
            try:
                H, p = stats.kruskal(
                    groups_data[0][feat].dropna(),
                    groups_data[1][feat].dropna(),
                    groups_data[2][feat].dropna()
                )
                sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'нет'))
                print(f"{feat:<15} {H:<15.4f} {p:<15.4e} {sig}")
                kw_results.append({'Feature': feat, 'H': H, 'p': p, 'significant': sig != 'нет'})
            except:
                print(f"{feat:<15} {'N/A':<15} {'N/A':<15}")
    
    # ============================================================
    # 6. ПОПАРНОЕ СРАВНЕНИЕ ГРУПП (Mann-Whitney U)
    # ============================================================
    print("\n" + "="*80)
    print("6. ПОПАРНОЕ СРАВНЕНИЕ ГРУПП (Mann-Whitney U)")
    print("="*80)
    
    group_pairs = [
        ('Critical', 'Moderate'),
        ('Critical', 'Stable'),
        ('Moderate', 'Stable')
    ]
    
    for g1, g2 in group_pairs:
        print(f"\n[*] {g1} vs {g2}:")
        print("-"*50)
        
        df_g1 = df[df['Group'] == g1]
        df_g2 = df[df['Group'] == g2]
        
        if len(df_g1) < 2 or len(df_g2) < 2:
            print(f"    Недостаточно данных: {g1}={len(df_g1)}, {g2}={len(df_g2)}")
            continue
        
        for feat in best_features:
            if feat in df_g1.columns and feat in df_g2.columns:
                try:
                    U, p = stats.mannwhitneyu(
                        df_g1[feat].dropna(),
                        df_g2[feat].dropna(),
                        alternative='two-sided'
                    )
                    mean1 = df_g1[feat].mean()
                    mean2 = df_g2[feat].mean()
                    diff = mean2 - mean1
                    sig = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else ''))
                    print(f"    {feat:<12}: {g1}={mean1:.3f}, {g2}={mean2:.3f}, diff={diff:+.3f}, p={p:.4f} {sig}")
                except:
                    pass
    
    # ============================================================
    # 7. ВРЕМЕННОЙ АНАЛИЗ (пациенты с несколькими записями)
    # ============================================================
    print("\n" + "="*80)
    print("7. ВРЕМЕННОЙ АНАЛИЗ (динамика по пациентам)")
    print("="*80)
    
    multi_record_patients = patient_stats[patient_stats['Записей'] > 1].index
    
    if len(multi_record_patients) > 0:
        print(f"\n[*] Пациенты с несколькими записями ({len(multi_record_patients)}):")
        
        for patient in multi_record_patients:
            df_patient = df[df['Patient_ID'] == patient].sort_values('datetime')
            print(f"\n  {patient}:")
            print(f"    {'Дата':<20} {'GCS':<6} {'PermEn':<10} {'MSPE':<10} {'delta_log':<12}")
            print("    " + "-"*60)
            
            for _, row in df_patient.iterrows():
                dt = str(row['datetime'])[:19]
                print(f"    {dt:<20} {row['Total']:<6} {row['PermEn']:.4f}    {row['MSPE']:.4f}    {row['delta_log']:.4f}")
            
            # Тренд
            if len(df_patient) >= 2:
                gcs_change = df_patient['Total'].iloc[-1] - df_patient['Total'].iloc[0]
                permen_change = df_patient['PermEn'].iloc[-1] - df_patient['PermEn'].iloc[0]
                
                if gcs_change > 0:
                    trend = "UP УЛУЧШЕНИЕ"
                elif gcs_change < 0:
                    trend = "DOWN УХУДШЕНИЕ"
                else:
                    trend = "== СТАБИЛЬНО"
                
                print(f"    Тренд GCS: {trend} ({gcs_change:+.0f})")
                print(f"    Изменение PermEn: {permen_change:+.4f}")
    
    # ============================================================
    # 8. ДЕСКРИПТИВНАЯ СТАТИСТИКА ПО ГРУППАМ
    # ============================================================
    print("\n" + "="*80)
    print("8. ДЕСКРИПТИВНАЯ СТАТИСТИКА ПО ГРУППАМ")
    print("="*80)
    
    desc_stats = df.groupby('Group')[best_features + ['Total']].agg(['mean', 'std', 'min', 'max'])
    
    for group in ['Critical', 'Moderate', 'Stable']:
        print(f"\n[*] {group}:")
        print("-"*70)
        print(f"{'Признак':<12} {'Среднее':<12} {'СтдОткл':<12} {'Мин':<12} {'Макс':<12}")
        print("-"*70)
        
        df_group = df[df['Group'] == group]
        for feat in best_features + ['Total']:
            if feat in df_group.columns:
                mean = df_group[feat].mean()
                std = df_group[feat].std()
                min_val = df_group[feat].min()
                max_val = df_group[feat].max()
                print(f"{feat:<12} {mean:<12.4f} {std:<12.4f} {min_val:<12.4f} {max_val:<12.4f}")
    
    # ============================================================
    # 9. ВИЗУАЛИЗАЦИЯ
    # ============================================================
    print("\n" + "="*80)
    print("9. СОЗДАНИЕ ВИЗУАЛИЗАЦИЙ")
    print("="*80)
    
    # Создаем фигуру с 6 подграфиками
    fig = plt.figure(figsize=(18, 14))
    
    # Цветовая схема для групп
    group_colors = {'Critical': '#FF4444', 'Moderate': '#FFB347', 'Stable': '#4CAF50'}
    
    # 1. Boxplot PermEn по группам
    ax1 = fig.add_subplot(2, 3, 1)
    df_plot = df.copy()
    df_plot['Group'] = pd.Categorical(df_plot['Group'], categories=['Critical', 'Moderate', 'Stable'], ordered=True)
    sns.boxplot(data=df_plot, x='Group', y='PermEn', ax=ax1, palette=group_colors)
    ax1.set_title('PermEn по группам', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Группа')
    ax1.set_ylabel('PermEn')
    ax1.grid(True, alpha=0.3)
    
    # Добавляем точки
    for i, group in enumerate(['Critical', 'Moderate', 'Stable']):
        y_vals = df[df['Group'] == group]['PermEn']
        x_vals = np.random.normal(i, 0.04, size=len(y_vals))
        ax1.scatter(x_vals, y_vals, alpha=0.6, color='black', s=30, zorder=5)
    
    # 2. Boxplot MSPE по группам
    ax2 = fig.add_subplot(2, 3, 2)
    sns.boxplot(data=df_plot, x='Group', y='MSPE', ax=ax2, palette=group_colors)
    ax2.set_title('MSPE по группам', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Группа')
    ax2.set_ylabel('MSPE')
    ax2.grid(True, alpha=0.3)
    
    for i, group in enumerate(['Critical', 'Moderate', 'Stable']):
        y_vals = df[df['Group'] == group]['MSPE']
        x_vals = np.random.normal(i, 0.04, size=len(y_vals))
        ax2.scatter(x_vals, y_vals, alpha=0.6, color='black', s=30, zorder=5)
    
    # 3. Boxplot delta_log по группам
    ax3 = fig.add_subplot(2, 3, 3)
    sns.boxplot(data=df_plot, x='Group', y='delta_log', ax=ax3, palette=group_colors)
    ax3.set_title('Delta Power (log) по группам', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Группа')
    ax3.set_ylabel('delta_log')
    ax3.grid(True, alpha=0.3)
    
    for i, group in enumerate(['Critical', 'Moderate', 'Stable']):
        y_vals = df[df['Group'] == group]['delta_log']
        x_vals = np.random.normal(i, 0.04, size=len(y_vals))
        ax3.scatter(x_vals, y_vals, alpha=0.6, color='black', s=30, zorder=5)
    
    # 4. Scatter: PermEn vs GCS
    ax4 = fig.add_subplot(2, 3, 4)
    for group in ['Critical', 'Moderate', 'Stable']:
        df_g = df[df['Group'] == group]
        ax4.scatter(df_g['Total'], df_g['PermEn'], 
                   c=group_colors[group], label=group, s=100, alpha=0.7, edgecolors='black')
    
    # Линия тренда
    z = np.polyfit(df['Total'], df['PermEn'], 1)
    p = np.poly1d(z)
    x_line = np.linspace(df['Total'].min(), df['Total'].max(), 100)
    ax4.plot(x_line, p(x_line), '--', color='gray', alpha=0.7, label=f'Тренд')
    
    r, pval = spearmanr(df['Total'], df['PermEn'])
    ax4.set_title(f'PermEn vs GCS\nr={r:.3f}, p={pval:.4f}', fontsize=14, fontweight='bold')
    ax4.set_xlabel('GCS')
    ax4.set_ylabel('PermEn')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Scatter: MSPE vs GCS
    ax5 = fig.add_subplot(2, 3, 5)
    for group in ['Critical', 'Moderate', 'Stable']:
        df_g = df[df['Group'] == group]
        ax5.scatter(df_g['Total'], df_g['MSPE'], 
                   c=group_colors[group], label=group, s=100, alpha=0.7, edgecolors='black')
    
    z = np.polyfit(df['Total'], df['MSPE'], 1)
    p = np.poly1d(z)
    ax5.plot(x_line, p(x_line), '--', color='gray', alpha=0.7)
    
    r, pval = spearmanr(df['Total'], df['MSPE'])
    ax5.set_title(f'MSPE vs GCS\nr={r:.3f}, p={pval:.4f}', fontsize=14, fontweight='bold')
    ax5.set_xlabel('GCS')
    ax5.set_ylabel('MSPE')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Корреляционная матрица лучших признаков
    ax6 = fig.add_subplot(2, 3, 6)
    corr_matrix = df[best_features + ['Total']].corr(method='spearman')
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
                ax=ax6, vmin=-1, vmax=1, square=True)
    ax6.set_title('Корреляционная матрица\n(Spearman)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    output_path = OUTPUT_DIR / 'detailed_analysis_by_groups.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n[OK] График сохранен: {output_path}")
    
    # ============================================================
    # ВТОРАЯ ФИГУРА: Детальные распределения
    # ============================================================
    fig2 = plt.figure(figsize=(16, 10))
    
    # 1. Violin plot PermEn
    ax1 = fig2.add_subplot(2, 2, 1)
    sns.violinplot(data=df_plot, x='Group', y='PermEn', ax=ax1, palette=group_colors, inner='box')
    ax1.set_title('Распределение PermEn по группам (Violin)', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Группа')
    ax1.grid(True, alpha=0.3)
    
    # 2. Violin plot MSPE
    ax2 = fig2.add_subplot(2, 2, 2)
    sns.violinplot(data=df_plot, x='Group', y='MSPE', ax=ax2, palette=group_colors, inner='box')
    ax2.set_title('Распределение MSPE по группам (Violin)', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Группа')
    ax2.grid(True, alpha=0.3)
    
    # 3. Распределение GCS (гистограмма)
    ax3 = fig2.add_subplot(2, 2, 3)
    for group in ['Critical', 'Moderate', 'Stable']:
        df_g = df[df['Group'] == group]
        ax3.hist(df_g['Total'], bins=range(3, 17), alpha=0.5, 
                label=f'{group} (n={len(df_g)})', color=group_colors[group], edgecolor='black')
    ax3.set_xlabel('GCS', fontsize=12)
    ax3.set_ylabel('Количество записей', fontsize=12)
    ax3.set_title('Распределение GCS по группам', fontsize=13, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_xticks(range(3, 16))
    
    # 4. PairPlot: PermEn vs MSPE
    ax4 = fig2.add_subplot(2, 2, 4)
    for group in ['Critical', 'Moderate', 'Stable']:
        df_g = df[df['Group'] == group]
        ax4.scatter(df_g['PermEn'], df_g['MSPE'], 
                   c=group_colors[group], label=f'{group} (n={len(df_g)})', 
                   s=80, alpha=0.7, edgecolors='black')
    
    ax4.set_xlabel('PermEn', fontsize=12)
    ax4.set_ylabel('MSPE', fontsize=12)
    ax4.set_title('PermEn vs MSPE по группам', fontsize=13, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path2 = OUTPUT_DIR / 'detailed_distributions.png'
    plt.savefig(output_path2, dpi=150, bbox_inches='tight')
    print(f"[OK] График сохранен: {output_path2}")
    
    # ============================================================
    # 10. ИТОГОВЫЕ ВЫВОДЫ
    # ============================================================
    print("\n" + "="*80)
    print("10. ИТОГОВЫЕ ВЫВОДЫ")
    print("="*80)
    
    # Лучшие корреляции
    best_corr = corr_all.head(6)
    
    print(f"""
[*] СТАТИСТИКА ДАННЫХ:
   - Всего записей: {len(df)}
   - Уникальных пациентов: {df['Patient_ID'].nunique()}
   - Диапазон GCS: {df['Total'].min()} - {df['Total'].max()}

[*] РАСПРЕДЕЛЕНИЕ ПО ГРУППАМ:
   - Critical (GCS 3-4): {len(df[df['Group']=='Critical'])} записей ({len(df[df['Group']=='Critical'])/len(df)*100:.1f}%)
   - Moderate (GCS 5-10): {len(df[df['Group']=='Moderate'])} записей ({len(df[df['Group']=='Moderate'])/len(df)*100:.1f}%)
   - Stable (GCS 11-15): {len(df[df['Group']=='Stable'])} записей ({len(df[df['Group']=='Stable'])/len(df)*100:.1f}%)

[+] ЛУЧШИЕ ПРИЗНАКИ (по корреляции с GCS):
""")
    
    for i, (_, row) in enumerate(best_corr.iterrows(), 1):
        print(f"   {i}. {row['Feature']}: r = {row['Spearman_r']:+.4f} {row['Significant_Spearman']}")
    
    # Средние значения по группам для ключевых признаков
    print(f"""
[*] СРЕДНИЕ ЗНАЧЕНИЯ КЛЮЧЕВЫХ ПРИЗНАКОВ ПО ГРУППАМ:

   {'Признак':<12} {'Critical':<12} {'Moderate':<12} {'Stable':<12}
   {'-'*48}""")
    
    for feat in ['PermEn', 'MSPE', 'delta_log']:
        critical_mean = df[df['Group']=='Critical'][feat].mean()
        moderate_mean = df[df['Group']=='Moderate'][feat].mean()
        stable_mean = df[df['Group']=='Stable'][feat].mean()
        print(f"   {feat:<12} {critical_mean:<12.4f} {moderate_mean:<12.4f} {stable_mean:<12.4f}")
    
    print(f"""
[*] КЛЮЧЕВЫЕ НАБЛЮДЕНИЯ:

   1. PermEn (перестановочная энтропия):
      - Critical: низкие значения ({df[df['Group']=='Critical']['PermEn'].mean():.4f})
      - Stable: высокие значения ({df[df['Group']=='Stable']['PermEn'].mean():.4f})
      - Тренд: UP рост PermEn -> улучшение состояния

   2. MSPE (мультимасштабная перестановочная энтропия):
      - Critical: низкие значения ({df[df['Group']=='Critical']['MSPE'].mean():.4f})
      - Stable: высокие значения ({df[df['Group']=='Stable']['MSPE'].mean():.4f})
      - Тренд: UP рост MSPE -> улучшение состояния

   3. delta_log (логарифм дельта-мощности):
      - Critical: низкие значения ({df[df['Group']=='Critical']['delta_log'].mean():.4f})
      - Stable: высокие значения ({df[df['Group']=='Stable']['delta_log'].mean():.4f})
      - Тренд: UP рост delta_log -> улучшение состояния

[*] ОГРАНИЧЕНИЯ:
   - [!] Малый размер выборки (n={len(df)})
   - [!] Группа Critical имеет мало записей ({len(df[df['Group']=='Critical'])})
   - [!] Дисбаланс классов влияет на надежность статистики

[*] РЕКОМЕНДАЦИИ:
   1. Увеличить выборку до минимум 50-100 записей
   2. Особенно нужны данные с GCS 3-4 (Critical)
   3. Больше записей на пациента для анализа динамики
   4. Использовать PermEn, MSPE, delta_log как основные маркеры
""")
    
    plt.show()
    
    print("\n[OK] Анализ завершен!")
    return df, corr_all


if __name__ == "__main__":
    df, correlations = main()
