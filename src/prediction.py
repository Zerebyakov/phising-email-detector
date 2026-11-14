
from pathlib import Path
import joblib

from src.preprocessing import preprocess_email

MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "model"
    / "phishing_tfidf_information_gain_random_forest.joblib"
)

THRESHOLD = 0.26124996417509333


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def predict_email(subject, body, model):
    raw_text = f"{subject or ''} {body or ''}".strip()

    processed_text = preprocess_email(raw_text)

    if not processed_text:
        raise ValueError("Subjek atau isi email harus diisi.")

    probabilities = model.predict_proba([processed_text])[0]

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "Model tidak memiliki kelas phishing (1)."
        )

    positive_index = classes.index(1)
    phishing_score = float(probabilities[positive_index])

    prediction = int(phishing_score >= THRESHOLD)

    return {
        "prediction": prediction,
        "label": (
            "Phishing" if prediction == 1
            else "Non-Phishing"
        ),
        "phishing_score": phishing_score,
        "threshold": THRESHOLD,
    }
