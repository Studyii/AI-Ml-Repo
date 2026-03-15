import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from pathlib import Path
import yaml
import sys

sys.path.append(str(Path(__file__).parent.parent))
from models.neural_network import NeuralNetwork
from data.preprocessor import Preprocessor

app = FastAPI(title="AI/ML Pipeline API", version="1.0.0", description="Model inference API")

# Global state
_model: Optional[NeuralNetwork] = None
_preprocessor: Optional[Preprocessor] = None
_config: dict = {}


class PredictRequest(BaseModel):
    features: List[List[float]]
    return_probabilities: bool = False


class PredictResponse(BaseModel):
    predictions: List[int]
    probabilities: Optional[List[List[float]]] = None
    model_version: str = "1.0.0"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str


@app.on_event("startup")
async def load_model():
    global _model, _preprocessor, _config
    config_path = Path(__file__).parent.parent / "config" / "config.yaml"
    with open(config_path) as f:
        full_config = yaml.safe_load(f)
    _config = full_config

    model_path = Path(full_config["api"]["model_path"])
    if model_path.exists():
        checkpoint = torch.load(model_path, map_location="cpu")
        model_cfg = full_config["model"]
        # These would be saved alongside the model in production
        _model = NeuralNetwork(
            input_dim=checkpoint.get("input_dim", 4),
            hidden_layers=model_cfg.get("hidden_layers", [128, 64, 32]),
            num_classes=checkpoint.get("num_classes", 3),
            dropout=0.0,
        )
        _model.load_state_dict(checkpoint["model_state"])
        _model.eval()
        print(f"Model loaded from {model_path}")
    else:
        print(f"Warning: No model found at {model_path}. Train first.")

    preprocessor_path = Path("checkpoints/preprocessor.pkl")
    if preprocessor_path.exists():
        _preprocessor = Preprocessor().load(str(preprocessor_path))


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        model_loaded=_model is not None,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Train the model first.")

    X = np.array(request.features, dtype=np.float32)
    if _preprocessor:
        X = _preprocessor.transform(X).astype(np.float32)

    with torch.no_grad():
        logits = _model(torch.FloatTensor(X))
        probs = torch.softmax(logits, dim=1).numpy()
        preds = probs.argmax(axis=1).tolist()

    return PredictResponse(
        predictions=preds,
        probabilities=probs.tolist() if request.return_probabilities else None,
    )


@app.get("/model/info")
async def model_info():
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    return {
        "parameters": _model.count_parameters(),
        "architecture": str(_model),
        "config": _config.get("model", {}),
    }
