
from pathlib import Path
import json
import joblib
import __main__

from src.preprocessing import preprocess_email
from src.model_components import BinaryMutualInformationSelector


# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "model"
    / "rf_tfidf_binary_mi_seven_datasets.joblib"
)

METADATA_PATH = (
    BASE_DIR
    / "model"
    / "model_metadata.json"
)


# ==========================================
# COMPATIBILITY FOR NOTEBOOK-SAVED MODEL
# ==========================================

# Model training sebelumnya menyimpan selector
# sebagai __main__.BinaryMutualInformationSelector.
# Daftarkan class agar joblib dapat menemukannya.

setattr(
    __main__,
    "BinaryMutualInformationSelector",
    BinaryMutualInformationSelector
)


# ==========================================
# LOAD METADATA
# ==========================================

def load_metadata():

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata tidak ditemukan: {METADATA_PATH}"
        )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


METADATA = load_metadata()

THRESHOLD = float(METADATA["threshold"])


# ==========================================
# LOAD MODEL
# ==========================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Model tidak mendukung predict_proba."
        )

    if 1 not in list(model.classes_):
        raise ValueError(
            "Model tidak memiliki kelas positif (1)."
        )

    return model


# ==========================================
# PREDICTION
# ==========================================

def predict_email(subject, body, model):

    raw_text = (
        f"{subject or ''} {body or ''}"
    ).strip()

    processed_text = preprocess_email(raw_text)

    if not processed_text:
        raise ValueError(
            "Subjek atau isi email harus diisi."
        )

    probabilities = model.predict_proba(
        [processed_text]
    )[0]

    classes = list(model.classes_)

    positive_index = classes.index(1)

    phishing_score = float(
        probabilities[positive_index]
    )

    prediction = int(
        phishing_score >= THRESHOLD
    )

    return {
        "prediction": prediction,
        "label": (
            "Phishing/Spam"
            if prediction == 1
            else "Benign/Legitimate"
        ),
        "phishing_score": phishing_score,
        "threshold": THRESHOLD,
    }
