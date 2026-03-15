import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)
from typing import List


class MetricsTracker:
    """Compute and store classification metrics."""

    @staticmethod
    def compute(y_true: List, y_pred: List, average: str = "weighted") -> dict:
        y_true, y_pred = np.array(y_true), np.array(y_pred)
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
            "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
            "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "report": classification_report(y_true, y_pred, zero_division=0),
        }
        return metrics

    @staticmethod
    def print_report(metrics: dict):
        print(f"\n{'='*50}")
        print(f"  Accuracy  : {metrics['accuracy']:.4f}")
        print(f"  F1 Score  : {metrics['f1']:.4f}")
        print(f"  Precision : {metrics['precision']:.4f}")
        print(f"  Recall    : {metrics['recall']:.4f}")
        print(f"{'='*50}")
        print("\nClassification Report:")
        print(metrics["report"])
