"""
Quick demo: trains all model types on Iris and prints results.
Run: python scripts/demo.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
import torch
import numpy as np
from data.loader import DataLoader
from data.preprocessor import Preprocessor
from models.model_factory import ModelFactory
from models.classical import ClassicalModel
from training.trainer import Trainer
from training.metrics import MetricsTracker
from evaluation.visualizer import Visualizer

CONFIG_PATH = Path(__file__).parent.parent / "config" / "config.yaml"


def run_demo():
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    torch.manual_seed(42)
    np.random.seed(42)

    # Load data
    data_cfg = {**config["data"], "seed": 42}
    loader = DataLoader(data_cfg).load()
    print(f"\nDataset summary: {loader.summary()}")

    # Preprocess
    pre = Preprocessor()
    loader.X_train, loader.y_train = pre.fit_transform(loader.X_train, loader.y_train)
    loader.X_val = pre.transform(loader.X_val)
    loader.X_test = pre.transform(loader.X_test)

    # ── Neural Network ──
    print("\n" + "="*50)
    print("Neural Network")
    print("="*50)
    nn_model = ModelFactory.create(config["model"], loader.input_dim, loader.num_classes)
    print(f"Parameters: {nn_model.count_parameters():,}")

    train_cfg = {**config["training"], "epochs": 30, "early_stopping_patience": 5}
    trainer = Trainer(nn_model, train_cfg)
    train_l, val_l, test_l = loader.get_torch_loaders(32)
    history = trainer.fit(train_l, val_l, "demo")
    metrics = trainer.evaluate(test_l)
    MetricsTracker.print_report(metrics)

    viz = Visualizer("outputs/plots")
    viz.plot_training_history(history)
    viz.plot_confusion_matrix(metrics["confusion_matrix"], loader.target_names)

    # ── Classical Models ──
    for model_type in ["random_forest", "gradient_boosting", "logistic_regression"]:
        print(f"\n{'='*50}")
        print(f"Classical: {model_type}")
        print("="*50)
        clf = ClassicalModel(model_type)
        clf.fit(loader.X_train, loader.y_train)
        preds = clf.predict(loader.X_test)
        metrics = MetricsTracker.compute(loader.y_test, preds)
        MetricsTracker.print_report(metrics)


if __name__ == "__main__":
    run_demo()
