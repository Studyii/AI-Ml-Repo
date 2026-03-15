"""
Main entry point for the AI/ML Pipeline.
Usage:
    python main.py --mode train
    python main.py --mode evaluate
    python main.py --mode tune
    python main.py --mode serve
    python main.py --mode classical --model random_forest
"""
import argparse
import yaml
import torch
from pathlib import Path

from data.loader import DataLoader
from data.preprocessor import Preprocessor
from models.model_factory import ModelFactory
from training.trainer import Trainer
from training.tuner import HyperparameterTuner
from evaluation.evaluator import Evaluator
from evaluation.visualizer import Visualizer


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def train(config: dict):
    print("=== Training Neural Network ===")
    data_cfg = {**config["data"], "seed": config["project"]["seed"]}
    loader = DataLoader(data_cfg).load()
    print(f"Data: {loader.summary()}")

    preprocessor = Preprocessor()
    loader.X_train, loader.y_train = preprocessor.fit_transform(loader.X_train, loader.y_train)
    loader.X_val = preprocessor.transform(loader.X_val)
    loader.X_test = preprocessor.transform(loader.X_test)
    preprocessor.save("checkpoints/preprocessor.pkl")

    model = ModelFactory.create(config["model"], loader.input_dim, loader.num_classes)
    print(f"Model parameters: {model.count_parameters():,}")

    train_cfg = {**config["training"], "seed": config["project"]["seed"]}
    trainer = Trainer(model, train_cfg)
    train_loader, val_loader, test_loader = loader.get_torch_loaders(config["data"]["batch_size"])

    history = trainer.fit(train_loader, val_loader, config["mlflow"]["experiment_name"])

    viz = Visualizer(config["evaluation"]["plots_dir"])
    viz.plot_training_history(history)

    evaluator = Evaluator(config["evaluation"])
    metrics = evaluator.evaluate_torch(model, test_loader, loader.target_names)
    return metrics


def train_classical(config: dict, model_type: str = "random_forest"):
    print(f"=== Training Classical Model: {model_type} ===")
    data_cfg = {**config["data"], "seed": config["project"]["seed"]}
    loader = DataLoader(data_cfg).load()

    from models.classical import ClassicalModel
    model = ClassicalModel(model_type)
    model.fit(loader.X_train, loader.y_train)
    model.save(f"checkpoints/{model_type}.pkl")

    evaluator = Evaluator(config["evaluation"])
    metrics = evaluator.evaluate_classical(model, loader.X_test, loader.y_test, loader.target_names)

    if hasattr(model.pipeline["model"], "feature_importances_"):
        viz = Visualizer(config["evaluation"]["plots_dir"])
        viz.plot_feature_importance(
            model.pipeline["model"].feature_importances_,
            loader.feature_names,
        )
    return metrics


def tune(config: dict):
    print("=== Hyperparameter Tuning ===")
    data_cfg = {**config["data"], "seed": config["project"]["seed"]}
    loader = DataLoader(data_cfg).load()

    preprocessor = Preprocessor()
    loader.X_train, loader.y_train = preprocessor.fit_transform(loader.X_train, loader.y_train)
    loader.X_val = preprocessor.transform(loader.X_val)

    tuner = HyperparameterTuner(loader, config["training"], n_trials=20)
    best_params = tuner.optimize()
    print(f"\nBest hyperparameters: {best_params}")
    return best_params


def serve(config: dict):
    import uvicorn
    api_cfg = config["api"]
    print(f"Starting API server at http://{api_cfg['host']}:{api_cfg['port']}")
    uvicorn.run("api.server:app", host=api_cfg["host"], port=api_cfg["port"], reload=True)


def main():
    parser = argparse.ArgumentParser(description="AI/ML Pipeline")
    parser.add_argument("--mode", choices=["train", "evaluate", "tune", "serve", "classical"],
                        default="train")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--model", default="random_forest",
                        help="Classical model type (for --mode classical)")
    args = parser.parse_args()

    config = load_config(args.config)
    torch.manual_seed(config["project"]["seed"])

    if args.mode == "train":
        train(config)
    elif args.mode == "classical":
        train_classical(config, args.model)
    elif args.mode == "tune":
        tune(config)
    elif args.mode == "serve":
        serve(config)
    elif args.mode == "evaluate":
        print("Load a checkpoint and run evaluation. Use --mode train first.")


if __name__ == "__main__":
    main()
