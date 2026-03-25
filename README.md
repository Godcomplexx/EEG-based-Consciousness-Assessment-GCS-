# EEG-based Consciousness Assessment (GCS Prediction)

## Overview

ML-powered system for assessing consciousness level using EEG signals.
Predicts Glasgow Coma Scale (GCS) score and classifies patients into Critical / Moderate / Stable groups.
Designed for real-time ICU monitoring with automated alerts.

## Problem

- Manual GCS assessment is **subjective** and depends on clinician experience
- Continuous monitoring of consciousness is labor-intensive
- Delayed detection of deterioration leads to worse patient outcomes
- Need for an **objective, automated** screening tool based on brain activity

## Solution

End-to-end pipeline from raw EEG to clinical decision:

```
EEG Signal (EDF) --> Preprocessing --> Feature Extraction --> ML Classification --> Alert System
                        |                    |                      |                   |
                   Bandpass filter      Entropy (PermEn,       Logistic Reg /      CRITICAL --> Alert!
                   0.5-45 Hz +         MSPE, SampEn) +        SVM / Gradient      MODERATE --> Observe
                   Notch 50 Hz         Spectral power         Boosting            STABLE   --> OK
                                       (delta, theta,
                                        alpha, beta)
```

### Key Design Decisions
- **Multi-channel analysis** (Fp1, Fp2, T3, T4) -- improves correlation by 87% vs single channel
- **Bandpass + notch filtering** -- improves feature correlation by 47%
- **Log-transformed spectral features** -- significantly better correlation with GCS
- **3-group classification** over regression -- more clinically actionable
- **LOOCV validation** -- appropriate for small medical datasets

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3 |
| Signal Processing | MNE-Python, SciPy |
| Feature Extraction | antropy, EntropyHub |
| ML Models | scikit-learn (Logistic Regression, SVM, Gradient Boosting, Random Forest) |
| Data Format | EDF (European Data Format) |
| Visualization | Matplotlib, Seaborn |

## Results

### Classification (3 groups: Critical / Moderate / Stable)

| Model | Accuracy |
|-------|----------|
| **Logistic Regression** | **76.2%** |
| **SVM** | **76.2%** |
| Gradient Boosting | 71.4% |
| Random Forest | 66.7% |

### Regression (exact GCS prediction)

| Model | MAE (GCS points) | Correlation |
|-------|-------------------|-------------|
| **Gradient Boosting** | **2.82** | **0.552** |
| Random Forest | 3.21 | 0.527 |

### Top Features (correlation with GCS)

| Feature | Correlation | Type |
|---------|-------------|------|
| PermEn | +0.668 | Permutation Entropy |
| delta_log | +0.652 | Log-transformed delta power |
| MSPE | +0.640 | Multiscale Permutation Entropy |
| alpha_log | +0.512 | Log-transformed alpha power |
| theta_log | +0.511 | Log-transformed theta power |

### Model Performance

![Classification Results](eegkoma/analysis_results/classification_results.png)

![LOOCV Regression Results](eegkoma/analysis_results/model_loocv_results.png)

![Correlation Heatmap](eegkoma/analysis_results/correlation_heatmap.png)

### More Visualizations

| | |
|---|---|
| ![Channel Comparison](eegkoma/analysis_results/single_vs_multi_channel.png) | ![Filtering Comparison](eegkoma/analysis_results/filtered_vs_no_filter_comparison.png) |
| ![Entropy Comparison](eegkoma/analysis_results/entropy_comparison.png) | ![Critical State Analysis](eegkoma/analysis_results/critical_state_analysis.png) |

## My Contribution

- Designed the full signal processing and ML pipeline architecture
- Implemented EEG preprocessing with multi-channel bandpass + notch filtering
- Extracted and compared 14+ features (6 entropy types + spectral power + log transforms)
- Built and evaluated 4 classification and 4 regression models with LOOCV
- Developed a real-time patient monitoring system with configurable alert thresholds
- Conducted comparative analysis of entropy libraries (antropy vs EntropyHub)

## Project Structure

```
eegkoma/
├── analysis_results/                    # Output plots and CSV results
│   ├── eeg_gcs_analysis_MULTI_CHANNEL_FAST.csv
│   ├── classification_results.png
│   ├── correlation_heatmap.png
│   └── ...
├── eeg_data/                            # Raw EDF files (21 recordings)
├── Coma.csv                             # Patient labels (Patient_ID, GCS)
├── process_eeg_multi_channel_fast.py    # [1] Preprocessing: EDF -> features CSV
├── model_classification.py              # [2] 3-group classification
├── model_loocv.py                       # [3] GCS regression with LOOCV
├── model_prediction.py                  # [4] Predict state change (IMPROVE/STABLE/WORSEN)
├── monitoring_system.py                 # [5] Real-time monitoring dashboard
└── model.py                             # Full model (EntropyHub, slower)
```

## Quick Start

```bash
# 1. Preprocess EEG data (extracts features from EDF files)
python eegkoma/process_eeg_multi_channel_fast.py

# 2. Run classification (Critical / Moderate / Stable)
python eegkoma/model_classification.py

# 3. Run regression (predict exact GCS score)
python eegkoma/model_loocv.py

# 4. Launch real-time monitoring dashboard
python eegkoma/monitoring_system.py
```

## Dataset

- **21 EDF recordings** from **12 patients**
- **GCS range**: 3-15
- **Channels**: Fp1, Fp2, T3, T4

| Group | GCS Range | Recordings |
|-------|-----------|------------|
| Critical | 3-4 | 2 |
| Moderate | 5-10 | 9 |
| Stable | 11-15 | 10 |

## Limitations & Future Work

- Small dataset (21 recordings) -- Critical class has only 2 samples
- Need 50-100+ recordings for robust validation, especially GCS 3-4
- Future: real-time EEG device integration, clinical trials, ROC-based threshold optimization

---

> For detailed technical analysis (filtering comparison, entropy benchmarks, feature correlations, monitoring thresholds), see [ANALYSIS.md](ANALYSIS.md)
