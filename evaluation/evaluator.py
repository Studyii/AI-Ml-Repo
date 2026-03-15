import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator
from training.metrics import MetricsTracker
from .visualizer import Visualizer


class Evaluator:
    """Evaluate both PyTorch and scikit-learn models."""

    def __init__(self, config: dict):
        self.config = config
        self.visualizer = Visualizer(config.get("plots_dir", "outputs/plots"))

    def evaluate_torch(self, model: nn.Module, test_loader, class_names=None) -> dict:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.eval().to(device)
        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for X, y in test_loader:
                X = X.to(device)
                logits = model(X)
                probs = torch.softmax(logits, dim=1).cpu().numpy()
                preds = logits.argmax(1).cpu().numpy()
                all_probs.extend(probs)
                all_preds.extend(preds)
                all_labels.extend(y.numpy())

        metrics = MetricsTracker.compute(all_labels, all_preds)
        MetricsTracker.print_report(metrics)

        if self.config.get("save_plots", True):
            self.visualizer.plot_confusion_matrix(
                metrics["confusion_matrix"], class_names, "confusion_matrix.png"
            )
        return metrics

    def evaluate_classical(self, model: BaseEstimator, X_test: np.ndarray,
                           y_test: np.ndarray, class_names=None) -> dict:
        preds = model.predict(X_test)
        metrics = MetricsTracker.compute(y_test, preds)
        MetricsTracker.print_report(metrics)

        if self.config.get("save_plots", True):
            self.visualizer.plot_confusion_matrix(
                metrics["confusion_matrix"], class_names, "confusion_matrix_classical.png"
            )
        return metrics
