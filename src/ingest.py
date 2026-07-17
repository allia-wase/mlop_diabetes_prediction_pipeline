"""Saves an uploaded CSV (same schema as the training data) into the
retraining database as a new UploadBatch + UploadedRow set."""
from __future__ import annotations

import io

import pandas as pd

from src.database import UploadBatch, UploadedRow, get_session
from src.preprocessing import FEATURE_COLUMNS, TARGET_COLUMN


def save_upload(filename: str, file_bytes: bytes) -> dict:
    df = pd.read_csv(io.BytesIO(file_bytes))
    missing = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna()

    session = get_session()
    try:
        batch = UploadBatch(filename=filename, row_count=len(df))
        session.add(batch)
        session.flush()  # assign batch.id

        for _, row in df.iterrows():
            session.add(UploadedRow(batch_id=batch.id, **row.to_dict()))

        session.commit()
        return {"batch_id": batch.id, "filename": filename, "row_count": len(df)}
    finally:
        session.close()
