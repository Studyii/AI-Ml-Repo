import numpy as np
import pandas as pd
from sklearn.datasets import load_iris, load_digits, fetch_california_housing
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset
import torch
from pathlib import Path


class DataLoader:
    """Unified data loader supporting built-in datasets and custom CSV files."""

    BUILTIN = {
        "iris": load_iris,
        "digits": load_digits,
        "california_housing": fetch_california_housing,
    }

    def __init__(self, config: dict):
        self.config = config
        self.X_train = self.X_val = self.X_test = None
        self.y_train = self.y_val = self.y_test = None
        self.feature_names = []
        self.target_names = []
        self.num_classes = 0
        self.input_dim = 0

    def load(self, source: str = None) -> "DataLoader":
        source = source or self.config.get("dataset", "iris")

        if source in self.BUILTIN:
            data = self.BUILTIN[source]()
            X, y = data.data, data.target
            self.feature_names = list(data.feature_names)
            self.target_names = list(getattr(data, "target_names", []))
        elif Path(source).exists():
            df = pd.read_csv(source)
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
            self.feature_names = list(df.columns[:-1])
        else:
            raise ValueError(f"Unknown dataset: {source}")

        self.num_classes = len(np.unique(y))
        self.input_dim = X.shape[1]
        self._split(X, y)
        return self

    def _split(self, X: np.ndarray, y: np.ndarray):
        test_size = self.config.get("test_size", 0.2)
        val_size = self.config.get("val_size", 0.1)
        seed = self.config.get("seed", 42)

        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y if self.num_classes > 1 else None
        )
        val_ratio = val_size / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=seed
        )

    def get_torch_loaders(self, batch_size: int = 32):
        def make_loader(X, y, shuffle=False):
            X_t = torch.FloatTensor(X)
            y_t = torch.LongTensor(y)
            return TorchDataLoader(TensorDataset(X_t, y_t), batch_size=batch_size, shuffle=shuffle)

        return (
            make_loader(self.X_train, self.y_train, shuffle=True),
            make_loader(self.X_val, self.y_val),
            make_loader(self.X_test, self.y_test),
        )

    def summary(self) -> dict:
        return {
            "train_size": len(self.X_train),
            "val_size": len(self.X_val),
            "test_size": len(self.X_test),
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "features": self.feature_names,
        }
