import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from tqdm import tqdm
import mlflow
from pathlib import Path
from typing import Optional
from .callbacks import EarlyStopping, ModelCheckpoint
from .metrics import MetricsTracker


class Trainer:
    """PyTorch model trainer with MLflow tracking, callbacks, and scheduling."""

    OPTIMIZERS = {
        "adam": optim.Adam,
        "sgd": optim.SGD,
        "rmsprop": optim.RMSprop,
        "adamw": optim.AdamW,
    }

    def __init__(self, model: nn.Module, config: dict):
        self.model = model
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        lr = config.get("learning_rate", 1e-3)
        opt_cls = self.OPTIMIZERS.get(config.get("optimizer", "adam"), optim.Adam)
        self.optimizer = opt_cls(model.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()
        self.scheduler = self._build_scheduler(config)
        self.history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    def _build_scheduler(self, config: dict) -> Optional[object]:
        sched = config.get("scheduler", "none")
        epochs = config.get("epochs", 50)
        if sched == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=epochs)
        elif sched == "step":
            return StepLR(self.optimizer, step_size=10, gamma=0.5)
        return None

    def _run_epoch(self, loader, train: bool = True) -> tuple:
        self.model.train(train)
        total_loss, correct, total = 0.0, 0, 0
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for X, y in loader:
                X, y = X.to(self.device), y.to(self.device)
                if train:
                    self.optimizer.zero_grad()
                out = self.model(X)
                loss = self.criterion(out, y)
                if train:
                    loss.backward()
                    self.optimizer.step()
                total_loss += loss.item() * len(y)
                correct += (out.argmax(1) == y).sum().item()
                total += len(y)
        return total_loss / total, correct / total

    def fit(self, train_loader, val_loader, experiment_name: str = "default"):
        epochs = self.config.get("epochs", 50)
        ckpt_dir = self.config.get("checkpoint_dir", "checkpoints")
        patience = self.config.get("early_stopping_patience", 10)

        early_stop = EarlyStopping(patience=patience)
        checkpoint = ModelCheckpoint(ckpt_dir)

        mlflow.set_experiment(experiment_name)
        with mlflow.start_run():
            mlflow.log_params(self.config)
            for epoch in tqdm(range(1, epochs + 1), desc="Training"):
                train_loss, train_acc = self._run_epoch(train_loader, train=True)
                val_loss, val_acc = self._run_epoch(val_loader, train=False)

                if self.scheduler:
                    self.scheduler.step()

                self.history["train_loss"].append(train_loss)
                self.history["val_loss"].append(val_loss)
                self.history["train_acc"].append(train_acc)
                self.history["val_acc"].append(val_acc)

                mlflow.log_metrics({
                    "train_loss": train_loss, "val_loss": val_loss,
                    "train_acc": train_acc, "val_acc": val_acc,
                }, step=epoch)

                checkpoint(self.model, val_acc, epoch)
                if early_stop(val_loss):
                    print(f"\nEarly stopping at epoch {epoch}")
                    break

        return self.history

    def evaluate(self, test_loader) -> dict:
        self.model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X, y in test_loader:
                X = X.to(self.device)
                preds = self.model(X).argmax(1).cpu()
                all_preds.extend(preds.numpy())
                all_labels.extend(y.numpy())
        return MetricsTracker.compute(all_labels, all_preds)
