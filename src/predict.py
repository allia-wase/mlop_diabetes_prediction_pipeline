"""Single-row prediction using the currently saved model + scaler."""
from __future__ import annotations

import joblib

from src.preprocessing import MODELS_DIR, load_scaler, row_dict_to_frame

MODEL_PATH = MODELS_DIR / "model.pkl"

LABELS = {0: "No diabetes", 1: "Diabetes"}


def predict_row(row: dict) -> dict:
    model = joblib.load(MODEL_PATH)
    scaler = load_scaler()

    frame = row_dict_to_frame(row)
    features = _transform_single(frame, scaler)

    prediction = int(model.predict(features)[0])
    probability = float(model.predict_proba(features)[0, 1])

    return {
        "prediction": prediction,
        "label": LABELS[prediction],
        "probability_diabetes": probability,
    }


def _transform_single(frame, scaler):
    from src.preprocessing import CONTINUOUS_COLUMNS

    out = frame.copy()
    out[CONTINUOUS_COLUMNS] = scaler.transform(out[CONTINUOUS_COLUMNS])
    return out
