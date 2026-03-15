import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
from pathlib import Path


class Preprocessor:
    """Handles scaling, encoding, and imputation."""

    def __init__(self, scaler_type: str = "standard"):
        self.scaler = StandardScaler() if scaler_type == "standard" else MinMaxScaler()
        self.imputer = SimpleImputer(strategy="mean")
        self.label_encoder = LabelEncoder()
        self._fitted = False

    def fit_transform(self, X: np.ndarray, y: np.ndarray = None):
        X = self.imputer.fit_transform(X)
        X = self.scaler.fit_transform(X)
        self._fitted = True
        if y is not None:
            y = self.label_encoder.fit_transform(y)
            return X, y
        return X

    def transform(self, X: np.ndarray):
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted before transform.")
        X = self.imputer.transform(X)
        return self.scaler.transform(X)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"scaler": self.scaler, "imputer": self.imputer}, path)

    def load(self, path: str):
        obj = joblib.load(path)
        self.scaler = obj["scaler"]
        self.imputer = obj["imputer"]
        self._fitted = True
        return self
