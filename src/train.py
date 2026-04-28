"""
train.py - Model training pipeline with walk-forward cross-validation
"""

import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, classification_report
from sklearn.model_selection import TimeSeriesSplit
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

from preprocess import generate_sensor_data, engineer_features, prepare_features


def walk_forward_cv(model, X, y, n_splits=5):
    """
    Walk-forward cross-validation for time-series data.
    Ensures training always precedes testing — prevents data leakage.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    f1_scores, auc_scores = [], []

    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        # Apply SMOTE only on training fold
        if y_train.sum() > 5:
            smote = SMOTE(random_state=42)
            X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        else:
            X_train_res, y_train_res = X_train, y_train

        model.fit(X_train_res, y_train_res)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        f1  = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)
        f1_scores.append(f1)
        auc_scores.append(auc)
        print(f"  Fold {fold+1}: F1={f1:.3f}, AUC={auc:.3f}")

    return np.mean(f1_scores), np.mean(auc_scores)


def train_all_models(X, y):
    """Train and compare baseline, Random Forest, and XGBoost."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=500, class_weight='balanced', random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
        "XGBoost":             XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            scale_pos_weight=(y == 0).sum() / (y == 1).sum(),
            eval_metric='logloss',
            random_state=42,
            verbosity=0
        ),
    }

    results = {}
    for name, model in models.items():
        print(f"\nTraining: {name}")
        f1, auc = walk_forward_cv(model, X, y)
        results[name] = {'f1': f1, 'auc': auc, 'model': model}
        print(f"  → Mean F1: {f1:.3f} | Mean AUC: {auc:.3f}")

    return results


def get_feature_importance(model, feature_names, top_n=15):
    """Print top feature importances."""
    if hasattr(model, 'feature_importances_'):
        imp = pd.Series(model.feature_importances_, index=feature_names)
        print(f"\nTop {top_n} Features:")
        print(imp.nlargest(top_n).to_string())


def save_model(model, path="models/best_model.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nModel saved to {path}")


if __name__ == "__main__":
    print("=== Predictive Maintenance — Training Pipeline ===\n")

    print("Step 1: Generating sensor data...")
    df = generate_sensor_data(n_machines=100)

    print("\nStep 2: Feature engineering...")
    df_feat = engineer_features(df)
    X, y, scaler = prepare_features(df_feat)

    print(f"\nDataset ready: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Failure rate: {y.mean():.2%}")

    print("\nStep 3: Training models with walk-forward CV...")
    results = train_all_models(X, y)

    # Pick best model by F1
    best_name = max(results, key=lambda k: results[k]['f1'])
    best_model = results[best_name]['model']
    print(f"\nBest model: {best_name} (F1={results[best_name]['f1']:.3f})")

    # Final fit on all data
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    best_model.fit(X_res, y_res)

    get_feature_importance(best_model, X.columns)
    save_model(best_model)

    print("\n=== Training complete ===")
