from .neural_network import NeuralNetwork, ResidualNetwork
from .classical import ClassicalModel


class ModelFactory:
    """Factory to instantiate models from config."""

    @staticmethod
    def create(config: dict, input_dim: int, num_classes: int):
        model_type = config.get("type", "neural_network")

        if model_type == "neural_network":
            return NeuralNetwork(
                input_dim=input_dim,
                hidden_layers=config.get("hidden_layers", [128, 64]),
                num_classes=num_classes,
                dropout=config.get("dropout", 0.3),
                activation=config.get("activation", "relu"),
            )
        elif model_type == "residual_network":
            return ResidualNetwork(
                input_dim=input_dim,
                hidden_dim=config.get("hidden_dim", 128),
                num_blocks=config.get("num_blocks", 4),
                num_classes=num_classes,
                dropout=config.get("dropout", 0.3),
            )
        elif model_type in ClassicalModel.MODELS:
            return ClassicalModel(model_type)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
