import pytest
import numpy as np
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.loader import DataLoader
from data.preprocessor import Preprocessor
from data.augmentation import Augmentor
from models.neural_network import NeuralNetwork, ResidualNetwork
from models.classical import ClassicalModel
from models.model_factory import ModelFactory
from training.metrics import MetricsTracker
from training.callbacks import EarlyStopping, ModelCheckpoint


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def data_config():
    return {"dataset": "iris", "test_size": 0.2, "val_size": 0.1, "seed": 42}


@pytest.fixture
def loaded_data(data_config):
    return DataLoader(data_config).load()


@pytest.fixture
def nn_model():
    return NeuralNetwork(input_dim=4, hidden_layers=[32, 16], num_classes=3, dropout=0.1)


# ── Data Tests ────────────────────────────────────────────────────────────────

class TestDataLoader:
    def test_load_iris(self, loaded_data):
        assert loaded_data.input_dim == 4
        assert loaded_data.num_classes == 3
        assert len(loaded_data.X_train) > 0

    def test_split_sizes(self, loaded_data):
        total = len(loaded_data.X_train) + len(loaded_data.X_val) + len(loaded_data.X_test)
        assert total == 150

    def test_torch_loaders(self, loaded_data):
        train_l, val_l, test_l = loaded_data.get_torch_loaders(batch_size=16)
        X, y = next(iter(train_l))
        assert X.shape[1] == 4
        assert y.dtype == torch.int64


class TestPreprocessor:
    def test_fit_transform(self, loaded_data):
        pre = Preprocessor()
        X_scaled, y_enc = pre.fit_transform(loaded_data.X_train, loaded_data.y_train)
        assert X_scaled.shape == loaded_data.X_train.shape
        assert np.abs(X_scaled.mean()) < 0.5

    def test_transform_without_fit_raises(self, loaded_data):
        pre = Preprocessor()
        with pytest.raises(RuntimeError):
            pre.transform(loaded_data.X_test)


class TestAugmentor:
    def test_gaussian_noise(self):
        aug = Augmentor(seed=0)
        X = np.ones((10, 4))
        X_noisy = aug.gaussian_noise(X, std=0.1)
        assert X_noisy.shape == X.shape
        assert not np.allclose(X, X_noisy)

    def test_smote_simple(self):
        aug = Augmentor(seed=0)
        X = np.random.randn(20, 4)
        y = np.array([0] * 10 + [1] * 10)
        X_aug, y_aug = aug.smote_simple(X, y, target_class=0, n_samples=5)
        assert len(X_aug) == 25


# ── Model Tests ───────────────────────────────────────────────────────────────

class TestNeuralNetwork:
    def test_forward_shape(self, nn_model):
        x = torch.randn(8, 4)
        out = nn_model(x)
        assert out.shape == (8, 3)

    def test_parameter_count(self, nn_model):
        assert nn_model.count_parameters() > 0

    def test_residual_network(self):
        model = ResidualNetwork(input_dim=4, hidden_dim=32, num_blocks=2, num_classes=3)
        x = torch.randn(8, 4)
        assert model(x).shape == (8, 3)


class TestClassicalModel:
    def test_fit_predict(self, loaded_data):
        model = ClassicalModel("random_forest")
        model.fit(loaded_data.X_train, loaded_data.y_train)
        preds = model.predict(loaded_data.X_test)
        assert len(preds) == len(loaded_data.X_test)

    def test_predict_proba(self, loaded_data):
        model = ClassicalModel("logistic_regression")
        model.fit(loaded_data.X_train, loaded_data.y_train)
        proba = model.predict_proba(loaded_data.X_test)
        assert proba.shape[1] == 3
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_invalid_model_raises(self):
        with pytest.raises(ValueError):
            ClassicalModel("invalid_model")


class TestModelFactory:
    def test_create_nn(self):
        cfg = {"type": "neural_network", "hidden_layers": [32], "dropout": 0.1}
        model = ModelFactory.create(cfg, input_dim=4, num_classes=3)
        assert isinstance(model, NeuralNetwork)

    def test_create_classical(self):
        cfg = {"type": "random_forest"}
        model = ModelFactory.create(cfg, input_dim=4, num_classes=3)
        assert isinstance(model, ClassicalModel)


# ── Training Tests ────────────────────────────────────────────────────────────

class TestCallbacks:
    def test_early_stopping_triggers(self):
        es = EarlyStopping(patience=3)
        for _ in range(3):
            assert not es(1.0)
        assert es(1.0)

    def test_early_stopping_resets(self):
        es = EarlyStopping(patience=3)
        es(1.0)
        assert not es(0.5)
        assert es.counter == 0


class TestMetrics:
    def test_compute_metrics(self):
        y_true = [0, 1, 2, 0, 1, 2]
        y_pred = [0, 1, 2, 0, 2, 1]
        metrics = MetricsTracker.compute(y_true, y_pred)
        assert "accuracy" in metrics
        assert "f1" in metrics
        assert 0.0 <= metrics["accuracy"] <= 1.0
