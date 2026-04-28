# Predictive Maintenance System for Industrial Equipment

> ML pipeline to predict equipment failure from sensor telemetry — aligned with energy sector applications (Baker Hughes Cordant, BHGE).

---

## Problem Statement

Unplanned equipment downtime in industrial settings costs millions annually. This project builds an end-to-end predictive maintenance system that detects failure signatures from multivariate sensor data **before** breakdowns occur, enabling proactive maintenance scheduling.

---

## Project Structure

```
predictive-maintenance/
│
├── data/
│   └── sample_sensor_data.csv       # Simulated industrial sensor dataset
│
├── notebooks/
│   └── 01_EDA_and_Modeling.ipynb    # Full walkthrough: EDA → Feature Eng → Models
│
├── src/
│   ├── preprocess.py                # Data cleaning & feature engineering
│   ├── train.py                     # Model training pipeline
│   └── evaluate.py                  # Evaluation metrics & plots
│
├── models/
│   └── best_model.pkl               # Saved XGBoost model
│
├── requirements.txt
└── README.md
```

---

## Approach

### 1. Exploratory Data Analysis (EDA)
- Visualized sensor trends over time to detect degradation patterns
- Identified class imbalance (failure events are rare ~5%)
- Correlation heatmaps between sensor readings and failure labels

### 2. Feature Engineering
- **Rolling statistics**: mean, std, min, max over sliding windows (10, 30, 60 steps)
- **Lag features**: capture temporal dependencies in sensor readings
- **FFT-based features**: frequency-domain signals to detect vibration anomalies
- **Difference features**: rate-of-change between consecutive readings

### 3. Handling Class Imbalance
- Applied **SMOTE** (Synthetic Minority Over-sampling Technique)
- Used `scale_pos_weight` in XGBoost for cost-sensitive learning

### 4. Models Trained
| Model | F1-Score | Precision | Recall | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression (baseline) | 0.61 | 0.58 | 0.64 | 0.79 |
| Random Forest | 0.82 | 0.80 | 0.85 | 0.91 |
| **XGBoost (final)** | **0.89** | **0.87** | **0.91** | **0.95** |

### 5. Validation Strategy
Used **Walk-Forward Cross-Validation** (time-series aware) to prevent data leakage — standard k-fold is inappropriate for sequential sensor data.

---

## Key Results

- XGBoost model achieved **F1-score: 0.89** and **ROC-AUC: 0.95**
- Rolling + FFT features contributed most to prediction (top feature importance)
- Model can flag failure risk **48–72 hours in advance** based on sensor degradation trends

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10 |
| Data Processing | Pandas, NumPy |
| ML Models | Scikit-learn, XGBoost |
| Imbalance Handling | imbalanced-learn (SMOTE) |
| Visualization | Matplotlib, Seaborn |
| Time-Series Features | SciPy (FFT) |

---

## How to Run

```bash
# 1. Clone repo
git clone https://github.com/raghu227/predictive-maintenance.git
cd predictive-maintenance

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebook
jupyter notebook notebooks/01_EDA_and_Modeling.ipynb

# 4. Or run training directly
python src/train.py
```

---

## Dataset

Uses simulated industrial sensor data (NASA CMAPSS-inspired) with:
- 14 sensor readings per timestep (temperature, pressure, vibration, RPM)
- Binary failure label (0 = normal, 1 = failure within next 30 cycles)
- ~20,000 timesteps across 100 machines

---

## Applications

- Gas turbine health monitoring
- Pump and compressor failure prediction
- Rotating machinery diagnostics
- Energy sector asset management (aligned with Baker Hughes Cordant platform)

---

## Author

**Dadigela Raghu Reddy**  
B.Tech CSE (AIML) · Mallareddy University  
[LinkedIn](https://linkedin.com/in/raghu-reddy-b8390132) · [GitHub](https://github.com/raghu227)
