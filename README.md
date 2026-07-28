# Diabetes Risk Predictor & Retraining Pipeline

![Python](https://img.shields.io/badge/Python-3.14-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![React](https://img.shields.io/badge/React-19-61DAFB)
![scikit--learn](https://img.shields.io/badge/scikit--learn-MLPClassifier-F7931E)

Predicts diabetes risk from the CDC BRFSS2015 Diabetes Health Indicators
dataset (`diabetes_binary_5050split_health_indicators_BRFSS2015.csv`), with
an end-to-end MLOps pipeline: **data upload → preprocessing → retraining →
prediction**, wrapped in a FastAPI backend and a React dashboard.

## Features

- **Prediction** — score a single row of the 21 BRFSS2015 features against
  the current model.
- **Retraining** — upload a new CSV batch, then fine-tune the existing
  (pretrained) model on it and compare before/after metrics.
- **Evaluation** — a notebook with EDA, stratified splitting, feature
  scaling, and hyperparameter tuning across six evaluation metrics.
- **Insights dashboard** — class balance, BMI distribution, and feature
  correlation, computed live from the raw dataset.
- **Dockerized** — backend and frontend both ship with their own
  Dockerfile, orchestrated via `docker-compose.yml`.

## Project structure

```
diabetes-predictor-pipeline/
├── notebook/
│   └── model_evaluation.ipynb   # EDA, training, tuning, evaluation
├── src/
│   ├── preprocessing.py         # Shared feature schema + scaler
│   ├── database.py              # SQLAlchemy models (uploads, runs)
│   ├── ingest.py                # Saves an uploaded CSV to the DB
│   ├── train.py                 # Retraining pipeline (warm_start fine-tune)
│   └── predict.py               # Scores a single row
├── api/
│   └── main.py                  # FastAPI app (see API reference below)
├── web/                          # React (Vite) dashboard
│   └── src/pages/
│       ├── Predict.jsx
│       ├── Retrain.jsx
│       └── Insights.jsx
├── models/                       # model.pkl, scaler.pkl, metrics.json
├── data/
│   ├── raw/                      # Original training CSV
│   └── db/retraining.db          # Uploaded batches (created on first upload)
├── scripts/
│   └── build_notebook.py         # Rebuilds the notebook + baseline model
├── Dockerfile / docker-compose.yml
└── requirements.txt
```

| Path | Purpose |
|---|---|
| `notebook/model_evaluation.ipynb` | Data exploration, preprocessing, model training with optimization + hyperparameter tuning, 6 evaluation metrics. Produces the baseline pretrained model. |
| `src/preprocessing.py` | Shared feature schema + scaler, used by the notebook, API, and retraining script. |
| `src/database.py` | SQLite (SQLAlchemy) models for uploaded retraining data and retraining run history. |
| `src/ingest.py` | Saves an uploaded CSV into the database. |
| `src/train.py` | Retraining pipeline: loads the pretrained model, fine-tunes it (`warm_start`) on unused uploaded batches, evaluates before/after on a fixed held-out split. |
| `src/predict.py` | Loads the current model + scaler and scores a single row. |
| `api/main.py` | FastAPI app — see [API reference](#api-reference). |
| `web/` | React (Vite) dashboard: Predict, Upload & Retrain, Insights pages. |
| `models/` | `model.pkl`, `scaler.pkl`, `metrics.json` — created by the notebook, overwritten by each retrain. |
| `data/raw/` | Original training CSV. |
| `data/db/retraining.db` | SQLite DB of uploaded batches (created on first upload). |

## How each rubric criterion is met

### Video demo (5 pts)
📹 **[Watch the demo video](#)** — camera on, walking through prediction
and retraining live.

*(link pending — see [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) /
[`DEMO_SCRIPT_SCREEN.md`](DEMO_SCRIPT_SCREEN.md) for the recording script;
replace the `#` above with the video URL once it's recorded and uploaded)*

### Retraining process (10 pts)
`POST /upload` saves an uploaded CSV to the SQLite DB (`src/ingest.py`);
`POST /retrain` (`src/train.py`) preprocesses that data with the same
scaler used at training time, then fine-tunes the *existing* saved model
(`MLPClassifier(warm_start=True)`) rather than training a new one from
scratch — this is the "pretrained model" reuse. All three required
triggers — upload+save, preprocessing, and pretrained-model retraining —
are demonstrated on the Upload & Retrain page.

### Prediction process (10 pts)
`POST /predict` (`src/predict.py`) takes a JSON row of the 21 features and
returns the predicted class + probability. The Predict page in the UI
exercises this against a real request and displays the correct label for
both high-risk and low-risk example profiles.

### Evaluation of models (10 pts)
`notebook/model_evaluation.ipynb` — EDA, stratified train/test split,
feature scaling, `MLPClassifier` with Adam optimizer, L2 regularization
(`alpha`), early stopping, and `GridSearchCV` hyperparameter tuning over
layer size and `alpha`. Reports six evaluation metrics: accuracy, log
loss, F1, precision, recall, and ROC-AUC.

### Deployment package (10 pts)
React web app (Predict / Upload & Retrain / Insights) talking to a
FastAPI backend, both Dockerized via `docker-compose.yml`. The Insights
page visualizes class balance, BMI distribution, and feature correlations
from the dataset — satisfying the "UI + Dockerized + data insights" bar
for the top tier.

## API reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check. |
| `POST` | `/predict` | Score a single row of 21 features. |
| `POST` | `/upload` | Save an uploaded CSV batch to the retraining DB. |
| `POST` | `/retrain` | Fine-tune the current model on unused uploaded batches. |
| `GET` | `/upload-history` | List uploaded batches and their retraining status. |
| `GET` | `/model-info` | Current model's metrics (`metrics.json`). |
| `GET` | `/insights` | Dataset-level stats: class balance, BMI histogram, feature correlations. |

Interactive docs are available at `/docs` once the backend is running.

## Getting started

### Backend

```bash
python -m venv .venv
.venv\Scripts\activate          # or: source .venv/bin/activate
pip install -r requirements.txt

# One-time: build the pretrained model (also regenerates the notebook outputs)
python scripts/build_notebook.py

uvicorn api.main:app --reload --port 8000
```

### Frontend

```bash
cd web
npm install
npm run dev       # http://localhost:5173
```

The frontend calls the API at `http://localhost:8000` by default; override
with a `VITE_API_URL` env var if needed.

### With Docker

```bash
docker compose up --build
```

- API: http://localhost:8000
- Web app: http://localhost:5173

`data/db` and `models` are mounted as volumes so uploaded data and
retrained models persist across container restarts.

## Demo

See [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md) (talking-points version) or
[`DEMO_SCRIPT_SCREEN.md`](DEMO_SCRIPT_SCREEN.md) (screen/say layout) for
the full walkthrough script, including a reset checklist to get back to a
clean baseline before recording.

Quick checklist:

1. **Prediction** — open the Predict page, fill in a form, submit, show
   the returned label + probability.
2. **Retraining** — on the Upload & Retrain page, upload a CSV (any subset
   of `data/raw/diabetes_binary_5050split_health_indicators_BRFSS2015.csv`
   works, e.g. `data/demo_retrain_sample.csv`), click **Retrain model**,
   and show the before/after metrics comparison. Check the Insights page
   afterwards to show the updated accuracy/ROC-AUC tiles.
