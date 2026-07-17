"""Retraining pipeline.

Loads the existing pretrained model + scaler (produced by the evaluation
notebook), fine-tunes it (via MLPClassifier's warm_start) on any uploaded
data that hasn't been used for retraining yet, evaluates before/after on a
fixed held-out split of the original dataset, and overwrites the saved
model with the fine-tuned version.
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.database import RetrainingRun, UploadBatch, UploadedRow, get_session
from src.preprocessing import (
    FEATURE_COLUMNS,
    MODELS_DIR,
    TARGET_COLUMN,
    load_raw_csv,
    load_scaler,
    save_scaler,
    transform_features,
)

MODEL_PATH = MODELS_DIR / "model.pkl"
ORIGINAL_DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data" / "raw" / "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
)
RANDOM_STATE = 42


def _held_out_eval_set(scaler):
    """Same split/random_state as the notebook, so before/after metrics on
    this fixed slice are directly comparable across retraining runs."""
    df = load_raw_csv(ORIGINAL_DATA_PATH)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    test_df = pd.concat([X_test, y_test], axis=1)
    return transform_features(test_df, scaler), y_test


def _evaluate(model, X, y) -> dict:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return {
        "accuracy": accuracy_score(y, y_pred),
        "log_loss": log_loss(y, y_proba),
        "f1_score": f1_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_proba),
    }


def fetch_unused_rows(session) -> tuple[pd.DataFrame, list[int]]:
    batches = session.query(UploadBatch).filter_by(used_for_retraining=False).all()
    if not batches:
        return pd.DataFrame(columns=FEATURE_COLUMNS + [TARGET_COLUMN]), []

    records = []
    for batch in batches:
        for row in batch.rows:
            records.append({col: getattr(row, col) for col in FEATURE_COLUMNS + [TARGET_COLUMN]})
    return pd.DataFrame(records), [b.id for b in batches]


def retrain() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "No pretrained model found at models/model.pkl. Run the evaluation "
            "notebook (notebook/model_evaluation.ipynb) first to create the baseline model."
        )

    model = joblib.load(MODEL_PATH)
    scaler = load_scaler()

    session = get_session()
    try:
        new_data, batch_ids = fetch_unused_rows(session)
        if new_data.empty:
            raise ValueError("No newly uploaded data available to retrain on. Upload a CSV first.")

        X_eval, y_eval = _held_out_eval_set(scaler)
        metrics_before = _evaluate(model, X_eval, y_eval)

        X_new = transform_features(new_data, scaler)
        y_new = new_data[TARGET_COLUMN]

        # warm_start=True (set at construction in the notebook) means this
        # continues optimizing the model's existing weights rather than
        # reinitializing them — the uploaded batch fine-tunes the pretrained
        # baseline instead of training a fresh model from scratch.
        model.fit(X_new, y_new)

        metrics_after = _evaluate(model, X_eval, y_eval)

        joblib.dump(model, MODEL_PATH)
        with open(MODELS_DIR / "metrics.json", "w") as f:
            json.dump({**metrics_after, "n_train": len(X_new), "n_test": len(X_eval)}, f, indent=2)

        for batch_id in batch_ids:
            batch = session.get(UploadBatch, batch_id)
            batch.used_for_retraining = True

        run = RetrainingRun(
            run_at=datetime.datetime.now(datetime.UTC),
            n_new_rows=len(new_data),
            metrics_before_json=json.dumps(metrics_before),
            metrics_after_json=json.dumps(metrics_after),
        )
        session.add(run)
        session.commit()

        return {
            "n_new_rows": len(new_data),
            "metrics_before": metrics_before,
            "metrics_after": metrics_after,
        }
    finally:
        session.close()


if __name__ == "__main__":
    result = retrain()
    print(json.dumps(result, indent=2))
