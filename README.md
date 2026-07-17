# Diabetes Risk Predictor & Retraining Pipeline

Predicts diabetes risk from the CDC BRFSS2015 Diabetes Health Indicators
dataset (`diabetes_binary_5050split_health_indicators_BRFSS2015.csv`), with
an end-to-end MLOps pipeline: data upload → preprocessing → retraining →
prediction, wrapped in a FastAPI backend and a React dashboard.

## Project structure

```
notebook/model_evaluation.ipynb   Data exploration, preprocessing, model
                                   training with optimization + hyperparameter
                                   tuning, 6 evaluation metrics. Produces the
                                   baseline pretrained model.
src/preprocessing.py              Shared feature schema + scaler, used by the
                                   notebook, API, and retraining script.
src/database.py                   SQLite (SQLAlchemy) models for uploaded
                                   retraining data and retraining run history.
src/ingest.py                     Saves an uploaded CSV into the database.
src/train.py                      Retraining pipeline: loads the pretrained
                                   model, fine-tunes it (warm_start) on
                                   unused uploaded batches, evaluates
                                   before/after on a fixed held-out split.
src/predict.py                    Loads the current model + scaler and scores
                                   a single row.
api/main.py                       FastAPI app: /predict, /upload, /retrain,
                                   /upload-history, /model-info, /insights.
web/                               React (Vite) dashboard: Predict, Upload &
                                   Retrain, Insights pages.
models/                           model.pkl, scaler.pkl, metrics.json
                                   (created by the notebook; overwritten by
                                   each retrain).
data/raw/                         Original training CSV.
data/db/retraining.db             SQLite DB of uploaded batches (created on
                                   first upload).
```

## How each rubric criterion is met

- **Retraining process**: `POST /upload` saves an uploaded CSV to the SQLite
  DB (`src/ingest.py`); `POST /retrain` (`src/train.py`) preprocesses that
  data with the same scaler used at training time, then fine-tunes the
  *existing* saved model (`MLPClassifier(warm_start=True)`) rather than
  training a new one from scratch — this is the "pretrained model" reuse.
- **Prediction process**: `POST /predict` (`src/predict.py`) takes a JSON
  row of the 21 features and returns the predicted class + probability.
  The Predict page in the UI exercises this against a real request.
- **Evaluation of models**: `notebook/model_evaluation.ipynb` — EDA,
  stratified train/test split, feature scaling, `MLPClassifier` with Adam
  optimizer, L2 regularization (`alpha`), early stopping, and
  `GridSearchCV` hyperparameter tuning over layer size and `alpha`.
  Reports accuracy, log loss, F1, precision, recall, and ROC-AUC.
- **Deployment package**: React web app (Predict / Upload & Retrain /
  Insights) talking to a FastAPI backend, both Dockerized via
  `docker-compose.yml`. The Insights page visualizes class balance, BMI
  distribution, and feature correlations from the dataset.

## Running locally (without Docker)

Backend:

```bash
python -m venv .venv
.venv\Scripts\activate          # or: source .venv/bin/activate
pip install -r requirements.txt

# One-time: build the pretrained model (also regenerates the notebook outputs)
python scripts/build_notebook.py

uvicorn api.main:app --reload --port 8000
```

Frontend:

```bash
cd web
npm install
npm run dev       # http://localhost:5173
```

The frontend calls the API at `http://localhost:8000` by default; override
with a `VITE_API_URL` env var if needed.

## Running with Docker

```bash
docker compose up --build
```

- API: http://localhost:8000
- Web app: http://localhost:5173

`data/db` and `models` are mounted as volumes so uploaded data and retrained
models persist across container restarts.

## Demo checklist (for the video)

1. **Prediction**: open the Predict page, fill in a form, submit, show the
   returned label + probability.
2. **Retraining**: on the Upload & Retrain page, upload a CSV (any subset of
   `data/raw/diabetes_binary_5050split_health_indicators_BRFSS2015.csv`
   works, e.g. a random sample of rows), then click "Retrain model" and
   show the before/after metrics comparison. Check the Insights page
   afterwards to show the updated accuracy/ROC-AUC tiles.
