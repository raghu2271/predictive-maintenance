"""
evaluate.py - Model evaluation metrics, confusion matrix, ROC curve
"""

import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_curve, auc, precision_recall_curve
)
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from preprocess import generate_sensor_data, engineer_features, prepare_features


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Failure'],
                yticklabels=['Normal', 'Failure'], ax=ax)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=150)
    plt.show()
    print("Saved: confusion_matrix.png")


def plot_roc_curve(y_true, y_prob, label="XGBoost"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color='#1D9E75', lw=2, label=f'{label} (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve — Failure Detection')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('roc_curve.png', dpi=150)
    plt.show()
    print("Saved: roc_curve.png")


def plot_precision_recall(y_true, y_prob):
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color='#534AB7', lw=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    plt.tight_layout()
    plt.savefig('precision_recall.png', dpi=150)
    plt.show()
    print("Saved: precision_recall.png")


def plot_feature_importance(model, feature_names, top_n=20):
    if not hasattr(model, 'feature_importances_'):
        print("Model does not support feature importances.")
        return
    imp = pd.Series(model.feature_importances_, index=feature_names).nlargest(top_n)
    fig, ax = plt.subplots(figsize=(8, 6))
    imp[::-1].plot(kind='barh', color='#378ADD', ax=ax)
    ax.set_title(f'Top {top_n} Feature Importances')
    ax.set_xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    plt.show()
    print("Saved: feature_importance.png")


def evaluate():
    print("Loading model and generating test data...")

    df = generate_sensor_data(n_machines=100)
    df_feat = engineer_features(df)
    X, y, scaler = prepare_features(df_feat)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False  # no shuffle for time-series
    )

    with open("models/best_model.pkl", "rb") as f:
        model = pickle.load(f)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Failure']))

    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_prob)
    plot_precision_recall(y_test, y_prob)
    plot_feature_importance(model, X.columns)


if __name__ == "__main__":
    evaluate()
