import time
import json
import os
from pathlib import Path
try:
    from sklearn.model_selection import train_test_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix, roc_auc_score, precision_recall_curve
except Exception:
    # Fallback implementations from simple_ml module
    from .simple_ml import train_test_split, SimpleTfidfVectorizer as TfidfVectorizer, SimpleMLPClassifier as MLPClassifier, classification_report
    import numpy as np
    def accuracy_score(y_true, y_pred):
        return np.mean(np.array(y_true) == np.array(y_pred))
    def precision_score(y_true, y_pred, zero_division=0):
        y_true = np.array(y_true); y_pred = np.array(y_pred)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return tp / (tp + fp) if (tp + fp) > 0 else zero_division
    def recall_score(y_true, y_pred, zero_division=0):
        y_true = np.array(y_true); y_pred = np.array(y_pred)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        return tp / (tp + fn) if (tp + fn) > 0 else zero_division
    def f1_score(y_true, y_pred, zero_division=0):
        p = precision_score(y_true, y_pred, zero_division)
        r = recall_score(y_true, y_pred, zero_division)
        return 2 * p * r / (p + r) if (p + r) > 0 else zero_division
    def confusion_matrix(y_true, y_pred):
        y_true = np.array(y_true); y_pred = np.array(y_pred)
        tp = np.sum((y_true == 1) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        return np.array([[tn, fp], [fn, tp]])
    def roc_auc_score(y_true, y_score):
        return None
    def precision_recall_curve(y_true, y_score):
        return np.array([]), np.array([]), np.array([])
import joblib
try:
    import pandas as pd
except Exception:
    import polars as pd  # type: ignore
    # Polars does not have the same api for dtype checks, but train.py does not use them directly


from .preprocessing import clean_text
from .dataset import load_and_clean_dataset, dataset_statistics

# Configurable paths (relative to project root)
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DEMO_DIR = BASE_DIR / "data" / "demo"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODEL_PATH = MODEL_DIR / "mlp_model.joblib"
DEFAULT_VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
DEFAULT_METADATA_PATH = MODEL_DIR / "model_metadata.json"

def train_model(
    dataset_path: str = None,
    test_size: float = 0.2,
    hidden_layers: tuple = (100, ),
    activation: str = "relu",
    solver: str = "adam",
    alpha: float = 0.0001,
    learning_rate_init: float = 0.001,
    max_iter: int = 200,
    batch_size: int = "auto",
) -> dict:
    """Train an MLP classifier on the provided (or demo) dataset.

    Returns a dictionary with metrics and model artefact information.
    """
    # Load dataset – use demo if none supplied
    if dataset_path is None:
        demo_files = list(DATA_DEMO_DIR.glob("*.csv"))
        if not demo_files:
            raise FileNotFoundError("No demo dataset found in data/demo")
        dataset_path = str(demo_files[0])
    df = load_and_clean_dataset(dataset_path)
    stats = dataset_statistics(df)

    # Split dataset (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=test_size, random_state=42, stratify=df["label"]
    )

    # Vectorizer (fit on training text)
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words="english")
    X_train_vec = vectorizer.fit_transform(X_train.apply(clean_text))
    X_test_vec = vectorizer.transform(X_test.apply(clean_text))

    # MLP classifier
    mlp = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        activation=activation,
        solver=solver,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        batch_size=batch_size,
        random_state=42,
        verbose=False,
    )

    start = time.time()
    mlp.fit(X_train_vec, y_train)
    training_time = time.time() - start

    # Predictions
    y_pred = mlp.predict(X_test_vec)
    y_proba = mlp.predict_proba(X_test_vec)[:, 1]  # probability of class 1 (fake)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    try:
        roc_auc = roc_auc_score(y_test, y_proba)
    except ValueError:
        roc_auc = None
    # Precision‑Recall curve data (sample 100 points)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)

    # Save artefacts
    joblib.dump(mlp, DEFAULT_MODEL_PATH)
    joblib.dump(vectorizer, DEFAULT_VECTORIZER_PATH)
    metadata = {
        "model_name": "mlp",
        "version": "1.0",
        "training_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": dataset_path,
        "dataset_stats": stats,
        "hyperparameters": {
            "hidden_layers": hidden_layers,
            "activation": activation,
            "solver": solver,
            "alpha": alpha,
            "learning_rate_init": learning_rate_init,
            "max_iter": max_iter,
            "batch_size": batch_size,
        },
        "metrics": {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "training_time_sec": training_time,
        },
    }
    with open(DEFAULT_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    result = {
        "metrics": metadata["metrics"],
        "hyperparameters": metadata["hyperparameters"],
        "training_time_sec": training_time,
        "model_path": str(DEFAULT_MODEL_PATH),
        "vectorizer_path": str(DEFAULT_VECTORIZER_PATH),
        "metadata_path": str(DEFAULT_METADATA_PATH),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "classification_report": classification_report(y_test, y_pred, output_dict=True),
        "precision_curve": precision_curve.tolist(),
        "recall_curve": recall_curve.tolist(),
        "roc_auc": roc_auc,
        "dataset_stats": stats,
    }
    return result
