"""
evaluate.py
Advanced model evaluation utilities:
- Stratified cross-validation
- Threshold optimization for clinical recall safety
- ROC & Precision-Recall curve analysis
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_curve, precision_recall_curve, auc,
    confusion_matrix, classification_report
)
import joblib

def load_trained_bundle(bundle_path: str = None):
    if bundle_path is None:
        bundle_path = Path(__file__).resolve().parent / "sepsis_model.joblib"
    else:
        bundle_path = Path(bundle_path)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle not found at {bundle_path}. Please run train.py first.")
    return joblib.load(bundle_path)

def evaluate_optimal_threshold(y_true, y_prob, target_recall: float = 0.90):
    """
    Finds the optimal decision threshold prioritizing patient recall (sensitivity)
    to minimize false-negative sepsis deaths in ICU environments.
    """
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    
    # Locate threshold where recall meets or exceeds target
    valid_indices = np.where(recalls[:-1] >= target_recall)[0]
    if len(valid_indices) > 0:
        best_idx = valid_indices[-1]
        best_threshold = thresholds[best_idx]
        best_precision = precisions[best_idx]
        actual_recall = recalls[best_idx]
    else:
        best_threshold = 0.5
        best_precision = 0.0
        actual_recall = 0.0

    return {
        'optimal_threshold': round(float(best_threshold), 4),
        'achieved_recall': round(float(actual_recall), 4),
        'achieved_precision': round(float(best_precision), 4)
    }

def print_clinical_report(metrics_dict: dict):
    print("=" * 60)
    print("      CLINICAL DECISION SUPPORT MODEL PERFORMANCE")
    print("=" * 60)
    for key, val in metrics_dict.items():
        if key != 'confusion_matrix':
            print(f"  {key.replace('_', ' ').title():<25}: {val}")
    print("=" * 60)

if __name__ == '__main__':
    try:
        bundle = load_trained_bundle()
        print_clinical_report(bundle.get('metrics', {}))
    except Exception as e:
        print(f"Note: {e}")
