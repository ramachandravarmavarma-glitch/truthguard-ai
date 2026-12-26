import joblib
import numpy as np
from pathlib import Path
from .preprocessing import clean_text

# Paths – same as in train module
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "mlp_model.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"

def load_artifacts():
    """Load the trained model and TF‑IDF vectorizer.
    Raises FileNotFoundError if they are missing.
    """
    if not MODEL_PATH.is_file() or not VECTORIZER_PATH.is_file():
        raise FileNotFoundError("Trained model or vectorizer not found. Train a model first.")
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer

def predict_text(text: str):
    """Return prediction, probability for real/fake, and confidence.
    Confidence is defined as the max of the two class probabilities.
    """
    if not text or not isinstance(text, str):
        raise ValueError("Input text must be a non‑empty string.")
    model, vectorizer = load_artifacts()
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    proba = model.predict_proba(X)[0]  # [real_prob, fake_prob] – order depends on label encoding
    # scikit‑learn's MLPClassifier respects the order of classes seen during fit.
    # In our training we used labels 0 (real) and 1 (fake) – so index 0 = real, 1 = fake.
    real_prob = float(proba[0])
    fake_prob = float(proba[1])
    prediction = 0 if real_prob >= fake_prob else 1
    confidence = max(real_prob, fake_prob) * 100.0
    return {
        "prediction": int(prediction),
        "real_probability": real_prob,
        "fake_probability": fake_prob,
        "confidence": confidence,
        "model_name": "mlp",
        "model_version": "1.0",
    }
