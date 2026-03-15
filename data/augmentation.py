import numpy as np


class Augmentor:
    """Data augmentation techniques for tabular data."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def gaussian_noise(self, X: np.ndarray, std: float = 0.01) -> np.ndarray:
        return X + self.rng.normal(0, std, X.shape)

    def feature_dropout(self, X: np.ndarray, drop_rate: float = 0.1) -> np.ndarray:
        mask = self.rng.random(X.shape) > drop_rate
        return X * mask

    def smote_simple(self, X: np.ndarray, y: np.ndarray, target_class: int, n_samples: int) -> tuple:
        """Simple SMOTE-like oversampling for a target class."""
        class_X = X[y == target_class]
        if len(class_X) < 2:
            return X, y
        synthetic = []
        for _ in range(n_samples):
            i, j = self.rng.choice(len(class_X), 2, replace=False)
            alpha = self.rng.random()
            synthetic.append(class_X[i] + alpha * (class_X[j] - class_X[i]))
        synthetic = np.array(synthetic)
        X_aug = np.vstack([X, synthetic])
        y_aug = np.concatenate([y, np.full(n_samples, target_class)])
        return X_aug, y_aug

    def mixup(self, X: np.ndarray, y: np.ndarray, alpha: float = 0.2) -> tuple:
        """Mixup augmentation."""
        lam = self.rng.beta(alpha, alpha)
        idx = self.rng.permutation(len(X))
        return lam * X + (1 - lam) * X[idx], y, y[idx], lam
