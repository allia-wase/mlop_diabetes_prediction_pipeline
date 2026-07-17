"""Shared preprocessing pipeline.

Used by the evaluation notebook, the retraining script, and the prediction
API so all three apply identical feature handling to the model.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "Diabetes_binary"

FEATURE_COLUMNS = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income",
]

# Continuous-ish features that benefit from standardization; the rest are
# already binary (0/1) or small ordinal codes and are left as-is.
CONTINUOUS_COLUMNS = ["BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"]

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SCALER_PATH = MODELS_DIR / "scaler.pkl"


def load_raw_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"Uploaded data is missing required columns: {sorted(missing)}")
    return df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()


def fit_scaler(df: pd.DataFrame) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(df[CONTINUOUS_COLUMNS])
    return scaler


def transform_features(df: pd.DataFrame, scaler: StandardScaler) -> pd.DataFrame:
    out = df[FEATURE_COLUMNS].copy()
    out[CONTINUOUS_COLUMNS] = scaler.transform(out[CONTINUOUS_COLUMNS])
    return out


def save_scaler(scaler: StandardScaler, path: Path = SCALER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: Path = SCALER_PATH) -> StandardScaler:
    return joblib.load(path)


def row_dict_to_frame(row: dict) -> pd.DataFrame:
    """Turn a single JSON prediction request into a one-row DataFrame with
    columns in the exact order the scaler/model expect."""
    missing = set(FEATURE_COLUMNS) - set(row.keys())
    if missing:
        raise ValueError(f"Missing features: {sorted(missing)}")
    return pd.DataFrame([{col: row[col] for col in FEATURE_COLUMNS}])
