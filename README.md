# AI/ML Pipeline Framework

A production-ready, modular machine learning pipeline supporting deep neural networks, classical ML models, hyperparameter tuning, MLflow tracking, and a FastAPI inference server.

---

## Project Structure

```
AI-Ml-Repo/
├── config/
│   └── config.yaml          # Central configuration
├── data/
│   ├── loader.py            # Dataset loading & train/val/test splitting
│   ├── preprocessor.py      # Scaling, imputation, encoding
│   └── augmentation.py      # Gaussian noise, SMOTE, Mixup
├── models/
│   ├── neural_network.py    # NeuralNetwork + ResidualNetwork (PyTorch)
│   ├── classical.py         # RF, GBM, SVM, LR, KNN (scikit-learn)
│   └── model_factory.py     # Factory pattern for model creation
├── training/
│   ├── trainer.py           # PyTorch trainer with MLflow + callbacks
│   ├── callbacks.py         # EarlyStopping, ModelCheckpoint, LRScheduler
│   ├── metrics.py           # Accuracy, F1, Precision, Recall, CM
│   └── tuner.py             # Optuna hyperparameter optimization
├── evaluation/
│   ├── evaluator.py         # Unified evaluator (torch + sklearn)
│   └── visualizer.py        # Training curves, CM, ROC, feature importance
├── api/
│   └── server.py            # FastAPI inference server
├── scripts/
│   └── demo.py              # Quick demo script
├── tests/
│   └── test_pipeline.py     # Pytest unit tests
├── main.py                  # CLI entry point
├── setup.py
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train a neural network

```bash
python main.py --mode train
```

### 3. Train a classical model

```bash
python main.py --mode classical --model random_forest
# Options: random_forest | gradient_boosting | svm | logistic_regression | knn
```

### 4. Hyperparameter tuning (Optuna)

```bash
python main.py --mode tune
```

### 5. Start the inference API

```bash
python main.py --mode serve
# API docs: http://localhost:8000/docs
```

### 6. Run the demo

```bash
python scripts/demo.py
```

### 7. Run tests

```bash
pytest tests/ -v
```

---

## Configuration

Edit `config/config.yaml` to change:

| Section | Key | Description |
|---------|-----|-------------|
| `data` | `dataset` | `iris`, `digits`, `california_housing`, or path to CSV |
| `model` | `type` | `neural_network`, `residual_network`, or classical model name |
| `model` | `hidden_layers` | List of hidden layer sizes |
| `training` | `epochs` | Max training epochs |
| `training` | `learning_rate` | Initial learning rate |
| `training` | `optimizer` | `adam`, `sgd`, `rmsprop`, `adamw` |
| `training` | `scheduler` | `cosine`, `step`, `none` |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| POST | `/predict` | Run inference |
| GET | `/model/info` | Model architecture info |

### Example prediction request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [[5.1, 3.5, 1.4, 0.2]], "return_probabilities": true}'
```

---

## Features

- **Neural Networks** — Configurable MLP and Residual Network with BatchNorm, Dropout
- **Classical ML** — Random Forest, Gradient Boosting, SVM, Logistic Regression, KNN
- **Data Pipeline** — Auto train/val/test split, StandardScaler, imputation
- **Augmentation** — Gaussian noise, feature dropout, SMOTE, Mixup
- **Training** — Early stopping, model checkpointing, LR scheduling
- **Experiment Tracking** — MLflow integration (metrics, params, artifacts)
- **Hyperparameter Tuning** — Optuna with 20+ trials
- **Evaluation** — Confusion matrix, ROC curves, feature importance plots
- **Serving** — FastAPI REST API with Pydantic validation
- **Testing** — Full pytest suite covering all modules
