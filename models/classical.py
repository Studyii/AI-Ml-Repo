import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class ClassicalModel:
    """Wrapper for scikit-learn classical ML models."""

    MODELS = {
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=200, random_state=42),
        "svm": SVC(probability=True, random_state=42),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=5),
    }

    def __init__(self, model_type: str = "random_forest"):
        if model_type not in self.MODELS:
            raise ValueError(f"Unknown model: {model_type}. Choose from {list(self.MODELS.keys())}")
        self.model_type = model_type
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model", self.MODELS[model_type]),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicalModel":
        self.pipeline.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)

    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path)

    @classmethod
    def load(cls, path: str, model_type: str = "random_forest") -> "ClassicalModel":
        obj = cls(model_type)
        obj.pipeline = joblib.load(path)
        return obj
