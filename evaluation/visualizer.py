import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Optional


class Visualizer:
    """Generate and save training/evaluation plots."""

    def __init__(self, output_dir: str = "outputs/plots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def plot_training_history(self, history: dict, filename: str = "training_history.png"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].plot(history["train_loss"], label="Train Loss")
        axes[0].plot(history["val_loss"], label="Val Loss")
        axes[0].set_title("Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].legend()

        axes[1].plot(history["train_acc"], label="Train Acc")
        axes[1].plot(history["val_acc"], label="Val Acc")
        axes[1].set_title("Accuracy")
        axes[1].set_xlabel("Epoch")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150)
        plt.close()
        print(f"Saved: {self.output_dir / filename}")

    def plot_confusion_matrix(self, cm: List[List[int]], class_names: Optional[List[str]],
                              filename: str = "confusion_matrix.png"):
        cm = np.array(cm)
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names or range(len(cm)),
                    yticklabels=class_names or range(len(cm)), ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150)
        plt.close()
        print(f"Saved: {self.output_dir / filename}")

    def plot_feature_importance(self, importances: np.ndarray, feature_names: List[str],
                                filename: str = "feature_importance.png"):
        idx = np.argsort(importances)[::-1]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(range(len(importances)), importances[idx])
        ax.set_xticks(range(len(importances)))
        ax.set_xticklabels([feature_names[i] for i in idx], rotation=45, ha="right")
        ax.set_title("Feature Importance")
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150)
        plt.close()
        print(f"Saved: {self.output_dir / filename}")

    def plot_roc_curves(self, y_true: np.ndarray, y_proba: np.ndarray,
                        class_names: Optional[List[str]], filename: str = "roc_curves.png"):
        from sklearn.metrics import roc_curve, auc
        from sklearn.preprocessing import label_binarize
        n_classes = y_proba.shape[1]
        y_bin = label_binarize(y_true, classes=range(n_classes))
        fig, ax = plt.subplots(figsize=(8, 6))
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
            label = class_names[i] if class_names else f"Class {i}"
            ax.plot(fpr, tpr, label=f"{label} (AUC={auc(fpr, tpr):.2f})")
        ax.plot([0, 1], [0, 1], "k--")
        ax.set_xlabel("FPR")
        ax.set_ylabel("TPR")
        ax.set_title("ROC Curves")
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=150)
        plt.close()
        print(f"Saved: {self.output_dir / filename}")
