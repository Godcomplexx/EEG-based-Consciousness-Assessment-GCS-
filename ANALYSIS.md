# Detailed Technical Analysis

Full analysis of EEG signal processing, feature engineering, and model evaluation.

For project overview, see [README.md](README.md).

---

## 1. Signal Processing Comparison

### 1.1 Filtering vs No Filtering

| Method | Mean entropy correlation |
|--------|------------------------|
| **With filtering** | **0.1712** |
| Without filtering | 0.1165 |

Filtering (0.5-45 Hz bandpass + 50 Hz notch) improves correlation by ~47%.

![Filtering Comparison](eegkoma/analysis_results/filtered_vs_no_filter_comparison.png)

### 1.2 Single Channel vs Multi-Channel

| Method | Mean correlation |
|--------|-----------------|
| 1 channel (T4) | 0.1712 |
| **4 channels (Fp1, Fp2, T3, T4)** | **0.3203** |

Multi-channel analysis improves correlation by **87%**.

![Channel Comparison](eegkoma/analysis_results/single_vs_multi_channel.png)

---

## 2. Feature Engineering

### 2.1 Spectral Features (PSD)
| Feature | Frequency Range | Description |
|---------|----------------|-------------|
| delta | 0.5-4 Hz | Deep sleep, coma |
| theta | 4-8 Hz | Drowsiness |
| alpha | 8-13 Hz | Relaxed wakefulness |
| beta | 13-30 Hz | Active thinking |

### 2.2 Entropy Types
| Feature | Description | Correlation with GCS |
|---------|------------|---------------------|
| **PermEn** | Permutation Entropy | **0.6684** |
| **MSPE** | Multiscale Permutation Entropy | **0.6400** |
| SampEn | Sample Entropy | 0.3023 |
| ApEn | Approximate Entropy | 0.3293 |
| FuzzEn | Fuzzy Entropy | 0.3293 |
| SpecEn | Spectral Entropy | 0.0969 |

### 2.3 Log Transformations
| Feature | Description | Correlation with GCS |
|---------|------------|---------------------|
| **delta_log** | log10(delta) | **0.6520** |
| **theta_log** | log10(theta) | **0.5107** |
| **alpha_log** | log10(alpha) | **0.5115** |
| beta_log | log10(beta) | 0.4512 |

---

## 3. Full Feature Correlation Ranking

| Feature | Correlation with GCS | Strength |
|---------|---------------------|----------|
| **PermEn** | **+0.6684** | Very Strong |
| **delta_log** | **+0.6520** | Very Strong |
| **MSPE** | **+0.6400** | Very Strong |
| theta_log | +0.5107 | Strong |
| alpha_log | +0.5115 | Strong |
| delta | +0.4514 | Strong |
| beta_log | +0.4512 | Strong |
| beta | +0.4101 | Strong |
| alpha | +0.3782 | Medium |
| theta | +0.3516 | Medium |
| ApEn | +0.3293 | Medium |
| FuzzEn | +0.3293 | Medium |
| SampEn | +0.3023 | Medium |
| SpecEn | +0.0969 | Weak |

![Correlation Heatmap](eegkoma/analysis_results/correlation_heatmap.png)

---

## 4. Model Results

### 4.1 Regression (LOOCV)

| Model | MAE (GCS points) | Correlation |
|-------|-------------------|-------------|
| **Gradient Boosting** | **2.82** | **0.552** |
| Random Forest | 3.21 | 0.527 |
| Ridge Regression | 4.33 | 0.285 |
| SVR | 4.48 | -0.238 |

![LOOCV Results](eegkoma/analysis_results/model_loocv_results.png)

### 4.2 Classification (3 Groups)

Groups:
- **Critical** (GCS 3-4) -- Urgent intervention
- **Moderate** (GCS 5-10) -- Monitoring required
- **Stable** (GCS 11-15) -- Stable condition

| Model | Accuracy | Notes |
|-------|----------|-------|
| **Logistic Regression** | **76.2%** | Top 5 features |
| **SVM** | **76.2%** | Top 5 features |
| Gradient Boosting | 71.4% | Top 5 features |
| Random Forest | 66.7% | Top 5 features |

Confusion Matrix (Logistic Regression):
```
                 Predicted:
                 Critical  Moderate  Stable
Actual Critical     0         2        0
Actual Moderate     0         7        2
Actual Stable       0         1        9
```

Correctly classified: 16/21 (76.2%)

![Classification Results](eegkoma/analysis_results/classification_results.png)

---

## 5. Entropy Library Comparison

| Aspect | antropy | EntropyHub |
|--------|---------|------------|
| **Speed** | ~0.1 sec | ~1.5 sec |
| Entropy types | 5-6 | 30+ |
| Multiscale analysis | Manual | Built-in |
| Values | Nearly identical | Nearly identical |

antropy is **20x faster** with practically identical results.

---

## 6. Real-time Monitoring System

### Alert Thresholds

| Feature | CRITICAL | WARNING | Normal |
|---------|----------|---------|--------|
| PermEn | < 0.15 | < 0.30 | 0.30-0.80 |
| MSPE | < 0.50 | < 0.60 | 0.60-0.95 |
| delta_log | < -11.5 | < -11.0 | -11.0 to -9.5 |
| SampEn | < 0.10 | < 0.25 | 0.25-0.70 |

### Trend Change Thresholds

| Feature | Alert if drop exceeds |
|---------|----------------------|
| PermEn | -0.15 (15%) |
| MSPE | -0.10 (10%) |
| delta_log | -0.5 units |
| SampEn | -0.10 (10%) |

### Usage

```python
from monitoring_system import PatientMonitor

monitor = PatientMonitor()
monitor.load_historical_data()

new_record = {
    'datetime': '2026-01-26 15:30:00',
    'PermEn': 0.45, 'MSPE': 0.68,
    'delta_log': -10.8, 'SampEn': 0.35
}

result = monitor.analyze_record("Patient_05", new_record)
if result['status'] == 'CRITICAL':
    send_alert_to_medical_staff()
```

---

## 7. Visualizations

![Temporal Analysis](eegkoma/analysis_results/improved_temporal_analysis.png)

![Critical State Analysis](eegkoma/analysis_results/critical_state_analysis.png)

![Entropy Comparison](eegkoma/analysis_results/entropy_comparison.png)
