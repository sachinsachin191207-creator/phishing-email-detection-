"""Reusable prediction helpers for the phishing email model."""
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "phishing_model.joblib"

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run 'python train_model.py' first.")
    return joblib.load(MODEL_PATH)

def predict_email(email_text: str, model=None):
    if not isinstance(email_text, str) or not email_text.strip():
        raise ValueError("Please enter a non-empty email message.")
    model = model or load_model()
    prediction = int(model.predict([email_text])[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(max(model.predict_proba([email_text])[0]))
    return {
        "label": "Phishing" if prediction == 1 else "Safe",
        "is_phishing": prediction == 1,
        "confidence": confidence,
        "warning": "This is a machine-learning estimate, not a guarantee. Verify suspicious messages through the sender's official website or phone number."
    }
