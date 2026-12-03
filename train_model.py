"""Train and evaluate the phishing email classifier."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "email_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "phishing_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

def main():
    data = pd.read_csv(DATA_PATH)
    if not {"text", "label"}.issubset(data.columns):
        raise ValueError("Dataset must contain 'text' and 'label' columns.")
    data = data.dropna(subset=["text", "label"])
    if data["label"].nunique() != 2:
        raise ValueError("Dataset must contain both classes: 0 (Safe), 1 (Phishing).")

    X_train, X_test, y_train, y_test = train_test_split(
        data["text"].astype(str), data["label"].astype(int),
        test_size=0.25, random_state=42, stratify=data["label"]
    )

    model = Pipeline([
        ("vectorizer", CountVectorizer(lowercase=True, stop_words="english")),
        ("classifier", MultinomialNB())
    ])
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "classification_report": classification_report(
            y_test, predictions, target_names=["Safe", "Phishing"],
            output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_samples": int(len(y_test)),
        "dataset_samples": int(len(data)),
        "note": "Metrics are from a small demonstration dataset and are not evidence of production performance."
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Accuracy: {metrics['accuracy']:.2%}")
    print(classification_report(y_test, predictions, target_names=["Safe", "Phishing"], zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; Safe, Phishing):")
    print(metrics["confusion_matrix"])

if __name__ == "__main__":
    main()
