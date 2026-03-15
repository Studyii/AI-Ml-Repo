import optuna
import torch
import torch.nn as nn
from models.neural_network import NeuralNetwork
from training.trainer import Trainer
from data.loader import DataLoader as MLDataLoader


class HyperparameterTuner:
    """Optuna-based hyperparameter optimization."""

    def __init__(self, data_loader: MLDataLoader, base_config: dict, n_trials: int = 30):
        self.data_loader = data_loader
        self.base_config = base_config
        self.n_trials = n_trials
        self.best_params = {}

    def _objective(self, trial: optuna.Trial) -> float:
        config = {
            **self.base_config,
            "learning_rate": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5),
            "optimizer": trial.suggest_categorical("optimizer", ["adam", "adamw", "sgd"]),
            "epochs": 20,
            "early_stopping_patience": 5,
        }
        hidden_layers = [
            trial.suggest_categorical(f"h{i}", [32, 64, 128, 256])
            for i in range(trial.suggest_int("n_layers", 1, 4))
        ]

        model = NeuralNetwork(
            input_dim=self.data_loader.input_dim,
            hidden_layers=hidden_layers,
            num_classes=self.data_loader.num_classes,
            dropout=config["dropout"],
        )
        trainer = Trainer(model, config)
        train_loader, val_loader, _ = self.data_loader.get_torch_loaders(
            self.base_config.get("batch_size", 32)
        )
        history = trainer.fit(train_loader, val_loader, experiment_name="optuna_trial")
        return max(history["val_acc"])

    def optimize(self) -> dict:
        study = optuna.create_study(direction="maximize")
        study.optimize(self._objective, n_trials=self.n_trials, show_progress_bar=True)
        self.best_params = study.best_params
        print(f"\nBest params: {self.best_params}")
        print(f"Best val accuracy: {study.best_value:.4f}")
        return self.best_params
