"""FastAPI backend: prediction, data upload, retraining trigger, and
dataset/model insights for the frontend dashboard."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.database import UploadBatch, get_session
from src.ingest import save_upload
from src.predict import predict_row
from src.preprocessing import FEATURE_COLUMNS, MODELS_DIR, TARGET_COLUMN
from src.train import ORIGINAL_DATA_PATH, retrain

app = FastAPI(title="Diabetes Predictor & Retraining API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    HighBP: float = Field(..., ge=0, le=1)
    HighChol: float = Field(..., ge=0, le=1)
    CholCheck: float = Field(..., ge=0, le=1)
    BMI: float = Field(..., ge=0)
    Smoker: float = Field(..., ge=0, le=1)
    Stroke: float = Field(..., ge=0, le=1)
    HeartDiseaseorAttack: float = Field(..., ge=0, le=1)
    PhysActivity: float = Field(..., ge=0, le=1)
    Fruits: float = Field(..., ge=0, le=1)
    Veggies: float = Field(..., ge=0, le=1)
    HvyAlcoholConsump: float = Field(..., ge=0, le=1)
    AnyHealthcare: float = Field(..., ge=0, le=1)
    NoDocbcCost: float = Field(..., ge=0, le=1)
    GenHlth: float = Field(..., ge=1, le=5)
    MentHlth: float = Field(..., ge=0, le=30)
    PhysHlth: float = Field(..., ge=0, le=30)
    DiffWalk: float = Field(..., ge=0, le=1)
    Sex: float = Field(..., ge=0, le=1)
    Age: float = Field(..., ge=1, le=13)
    Education: float = Field(..., ge=1, le=6)
    Income: float = Field(..., ge=1, le=8)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        return predict_row(request.model_dump())
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="No trained model found. Run notebook/model_evaluation.ipynb first.",
        )


@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted")
    content = await file.read()
    try:
        return save_upload(file.filename, content)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/retrain")
def trigger_retrain():
    try:
        return retrain()
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/upload-history")
def upload_history():
    session = get_session()
    try:
        batches = session.query(UploadBatch).order_by(UploadBatch.id.desc()).all()
        return [
            {
                "id": b.id,
                "filename": b.filename,
                "uploaded_at": b.uploaded_at.isoformat(),
                "row_count": b.row_count,
                "used_for_retraining": b.used_for_retraining,
            }
            for b in batches
        ]
    finally:
        session.close()


@app.get("/model-info")
def model_info():
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="No metrics available yet")
    with open(metrics_path) as f:
        return json.load(f)


@app.get("/insights")
def insights():
    df = pd.read_csv(ORIGINAL_DATA_PATH)

    class_balance = df[TARGET_COLUMN].value_counts().sort_index().to_dict()

    corr = df[FEATURE_COLUMNS + [TARGET_COLUMN]].corr()[TARGET_COLUMN].drop(TARGET_COLUMN)
    top_correlated = (
        corr.abs().sort_values(ascending=False).head(8).index.tolist()
    )
    correlation_with_target = [
        {"feature": f, "correlation": round(float(corr[f]), 4)} for f in top_correlated
    ]

    bmi_bins = pd.cut(df["BMI"], bins=[0, 18.5, 25, 30, 35, 40, 100])
    bmi_by_class = (
        df.groupby([bmi_bins, TARGET_COLUMN], observed=True).size().unstack(fill_value=0)
    )
    bmi_histogram = [
        {
            "range": str(idx),
            "no_diabetes": int(row.get(0.0, 0)),
            "diabetes": int(row.get(1.0, 0)),
        }
        for idx, row in bmi_by_class.iterrows()
    ]

    feature_means_by_class = (
        df.groupby(TARGET_COLUMN)[["HighBP", "HighChol", "PhysActivity", "Smoker", "HvyAlcoholConsump", "DiffWalk"]]
        .mean()
        .round(3)
        .to_dict(orient="index")
    )

    return {
        "n_rows": len(df),
        "class_balance": {"no_diabetes": int(class_balance.get(0.0, 0)), "diabetes": int(class_balance.get(1.0, 0))},
        "correlation_with_target": correlation_with_target,
        "bmi_histogram": bmi_histogram,
        "feature_means_by_class": feature_means_by_class,
    }
