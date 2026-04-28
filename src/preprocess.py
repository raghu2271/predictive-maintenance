"""
preprocess.py - Data cleaning and feature engineering for predictive maintenance
"""

import numpy as np
import pandas as pd
from scipy.fft import fft
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


def generate_sensor_data(n_machines=100, seed=42):
    """
    Generate simulated industrial sensor dataset (NASA CMAPSS-inspired).
    Returns DataFrame with sensor readings and failure labels.
    """
    np.random.seed(seed)
    records = []

    for machine_id in range(n_machines):
        n_cycles = np.random.randint(150, 350)
        failure_point = n_cycles  # machine fails at end

        for cycle in range(1, n_cycles + 1):
            degradation = cycle / n_cycles  # 0 to 1 as machine ages

            record = {
                'machine_id': machine_id,
                'cycle': cycle,
                # Temperature sensors (rise with degradation)
                'sensor_temp_1': 445 + degradation * 20 + np.random.normal(0, 2),
                'sensor_temp_2': 549 + degradation * 15 + np.random.normal(0, 3),
                # Pressure sensors
                'sensor_pressure_1': 1.3 + degradation * 0.3 + np.random.normal(0, 0.05),
                'sensor_pressure_2': 14.62 + degradation * 0.5 + np.random.normal(0, 0.1),
                # Vibration (spikes near failure)
                'sensor_vibration': 0.02 + degradation ** 2 * 0.15 + np.random.normal(0, 0.005),
                # RPM (drops near failure)
                'sensor_rpm': 2388 - degradation * 50 + np.random.normal(0, 10),
                # Flow sensors
                'sensor_flow_1': 1020 - degradation * 30 + np.random.normal(0, 5),
                'sensor_flow_2': 8138 - degradation * 200 + np.random.normal(0, 50),
                # Efficiency (drops with age)
                'sensor_efficiency': 0.34 - degradation * 0.05 + np.random.normal(0, 0.005),
                # Exhaust temperature
                'sensor_exhaust': 392 + degradation * 30 + np.random.normal(0, 4),
                # Bleed enthalpy
                'sensor_bleed': 23.4 + degradation * 2 + np.random.normal(0, 0.3),
                # High pressure turbine coolant
                'sensor_hptc': 100 + degradation * 5 + np.random.normal(0, 1),
                # Remaining useful life
                'RUL': failure_point - cycle,
                # Binary failure label: 1 if failure within 30 cycles
                'failure': 1 if (failure_point - cycle) <= 30 else 0
            }
            records.append(record)

    df = pd.DataFrame(records)
    print(f"Generated dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Failure rate: {df['failure'].mean():.2%}")
    return df


def add_rolling_features(df, sensor_cols, windows=[10, 30, 60]):
    """Add rolling mean, std, min, max for each sensor and window size."""
    df = df.copy()
    for col in sensor_cols:
        for w in windows:
            grp = df.groupby('machine_id')[col]
            df[f'{col}_roll_mean_{w}'] = grp.transform(lambda x: x.rolling(w, min_periods=1).mean())
            df[f'{col}_roll_std_{w}']  = grp.transform(lambda x: x.rolling(w, min_periods=1).std().fillna(0))
            df[f'{col}_roll_min_{w}']  = grp.transform(lambda x: x.rolling(w, min_periods=1).min())
            df[f'{col}_roll_max_{w}']  = grp.transform(lambda x: x.rolling(w, min_periods=1).max())
    return df


def add_lag_features(df, sensor_cols, lags=[1, 5, 10]):
    """Add lag features to capture temporal dependencies."""
    df = df.copy()
    for col in sensor_cols:
        for lag in lags:
            df[f'{col}_lag_{lag}'] = df.groupby('machine_id')[col].shift(lag)
    df.fillna(method='bfill', inplace=True)
    return df


def add_diff_features(df, sensor_cols):
    """Add rate-of-change (difference) features."""
    df = df.copy()
    for col in sensor_cols:
        df[f'{col}_diff'] = df.groupby('machine_id')[col].diff().fillna(0)
    return df


def add_fft_features(df, sensor_cols, window=30):
    """Add FFT-based frequency-domain features for vibration/cyclic patterns."""
    df = df.copy()
    for col in [c for c in sensor_cols if 'vibration' in c or 'rpm' in c]:
        def fft_energy(x):
            result = []
            for i in range(len(x)):
                start = max(0, i - window + 1)
                segment = x[start:i+1]
                if len(segment) >= 4:
                    freqs = np.abs(fft(segment))
                    result.append(np.sum(freqs[1:len(freqs)//2] ** 2))
                else:
                    result.append(0.0)
            return result

        df[f'{col}_fft_energy'] = df.groupby('machine_id')[col].transform(
            lambda x: fft_energy(x.values)
        )
    return df


def engineer_features(df):
    """Full feature engineering pipeline."""
    sensor_cols = [c for c in df.columns if c.startswith('sensor_')]

    print("Adding rolling features...")
    df = add_rolling_features(df, sensor_cols, windows=[10, 30])

    print("Adding lag features...")
    df = add_lag_features(df, sensor_cols, lags=[1, 5])

    print("Adding difference features...")
    df = add_diff_features(df, sensor_cols)

    print("Adding FFT features...")
    df = add_fft_features(df, sensor_cols)

    print(f"Feature engineering complete. Total features: {df.shape[1]}")
    return df


def prepare_features(df):
    """Split into X, y and scale features."""
    drop_cols = ['machine_id', 'cycle', 'RUL', 'failure']
    sensor_cols = [c for c in df.columns if c not in drop_cols]

    X = df[sensor_cols].copy()
    y = df['failure'].copy()

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

    return X_scaled, y, scaler


if __name__ == "__main__":
    df_raw = generate_sensor_data(n_machines=100)
    df_raw.to_csv("data/sample_sensor_data.csv", index=False)
    print("Saved: data/sample_sensor_data.csv")

    df_feat = engineer_features(df_raw)
    X, y, scaler = prepare_features(df_feat)
    print(f"\nReady for modeling: X={X.shape}, y={y.shape}")
    print(f"Class distribution:\n{y.value_counts()}")
