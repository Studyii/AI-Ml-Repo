import torch
import torch.nn as nn
from pathlib import Path


class EarlyStopping:
    """Stop training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class ModelCheckpoint:
    """Save the best model checkpoint."""

    def __init__(self, directory: str, filename: str = "best_model.pt"):
        self.path = Path(directory) / filename
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.best_score = -float("inf")

    def __call__(self, model: nn.Module, score: float, epoch: int):
        if score > self.best_score:
            self.best_score = score
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "score": score}, self.path)


class LRSchedulerCallback:
    """Reduce LR on plateau."""

    def __init__(self, optimizer, factor: float = 0.5, patience: int = 5):
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        self.scheduler = ReduceLROnPlateau(optimizer, factor=factor, patience=patience, verbose=True)

    def __call__(self, val_loss: float):
        self.scheduler.step(val_loss)
