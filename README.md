# Diabetes Risk Predictor: ML Pipeline

African Leadership University, BSE. Machine Learning Pipeline (summative assignment).

An end-to-end machine learning pipeline built on tabular survey data. A neural network (`MLPClassifier`) predicts whether a respondent has diabetes or prediabetes from 21 CDC BRFSS2015 health indicators. It runs behind a FastAPI service with a React dashboard, ships in Docker, and can be retrained from the browser by uploading new CSV batches and clicking a button.

## Links

| | |
|---|---|
| Video demo (YouTube) | https://youtu.be/cEPY1-do7UA |
| GitHub repo | https://github.com/allia-wase/mlop_diabetes_prediction_pipeline |

No public live URL — this project is designed to run locally or via `docker compose`; see [Setup](#setup) below.

## Project description

Diabetes is diagnosed with a blood test, but the CDC's annual BRFSS phone survey asks people about their health behaviors and conditions instead, which is far cheaper to collect at scale. This project trains a model to predict diabetes status from those self-reported indicators, and wraps it in a full lifecycle: data upload, preprocessing, training, evaluation, deployment, and a retraining loop that lets a user push new data into the model without touching code.

The dataset is Kaggle's [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) (`diabetes_binary_5050split_health_indicators_BRFSS2015.csv`), a cleaned, class-balanced subset of the CDC's 2015 BRFSS survey. It ships with this repo: 70,692 rows, 21 features (blood pressure, cholesterol, BMI, smoking, physical activity, general/mental/physical health, age, education, income, and more), one binary target (`Diabetes_binary`: 0 = no diabetes, 1 = prediabetes/diabetes). The classes are deliberately balanced 50/50 by the dataset's own construction, which is why the majority-class baseline below is ~50% rather than the more typical 85–90% for this survey.

An 80/20 stratified train/test split is carved out with a fixed `random_state`, so the held-out test set stays identical across the notebook and every retraining run:

| Split | Rows |
|---|---|
| Train | 56,553 |
| Test | 14,139 |

Continuous-ish features (`BMI`, `GenHlth`, `MentHlth`, `PhysHlth`, `Age`, `Education`, `Income`) are standardized with a `StandardScaler` fit on train only; the rest are already binary indicators. The fitted scaler is saved and reused by the API and the retraining pipeline, so there's no train/serve skew.

The model is an `MLPClassifier` (feed-forward neural network) trained with the Adam optimizer, L2 regularization (`alpha`), early stopping (`validation_fraction=0.1`, `n_iter_no_change=10`), and `GridSearchCV` hyperparameter tuning (3-fold CV, scored on F1) over hidden-layer size and `alpha`.

### Results on the held-out 14,139-row test set

Best hyperparameters from grid search: `hidden_layer_sizes=(32,)`, `alpha=0.001` (`models/metrics.json`).

| Metric | Score |
|---|---|
| Accuracy | 0.7503 |
| Precision | 0.7302 |
| Recall | 0.7939 |
| F1 score | 0.7607 |
| ROC AUC | 0.8304 |
| Log loss | 0.5017 |

Confusion matrix `[[4996, 2074], [1457, 5612]]`: 2,074 false positives and 1,457 missed diabetes cases out of 14,139. Because the dataset is balanced 50/50 by construction, the majority-class baseline is ~0.50 accuracy — the model's 0.75 is a real lift, not an artefact of class imbalance.

A few honest caveats. BRFSS is self-reported survey data, not lab-confirmed diagnoses, so labels inherit whatever respondents got wrong or omitted. The features are coarse (e.g. `Age` is a 13-bucket code, not a real age), which caps how sharp any model built on them can be. This is a pipeline-engineering project, not a diagnostic tool.

## Repository structure

```
diabetes-predictor-pipeline/
├── README.md
├── notebook/
│   └── model_evaluation.ipynb    # EDA, preprocessing, training, tuning, evaluation
├── src/
│   ├── preprocessing.py          # Shared feature schema + scaler (notebook, API, retraining)
│   ├── database.py               # SQLAlchemy models (uploads, retraining runs)
│   ├── ingest.py                 # Saves an uploaded CSV to the DB
│   ├── train.py                  # Retraining pipeline (warm_start fine-tune)
│   └── predict.py                # Scores a single row (backs POST /predict)
├── api/
│   └── main.py                   # FastAPI: /predict /upload /retrain /upload-history /model-info /insights
├── web/                           # React (Vite) dashboard
│   └── src/pages/
│       ├── Predict.jsx
│       ├── Retrain.jsx
│       └── Insights.jsx
├── models/
│   ├── model.pkl                 # Trained model (also the pretrained retraining base)
│   ├── scaler.pkl                # Fitted StandardScaler
│   └── metrics.json              # Live metrics, overwritten by each retrain
├── data/
│   ├── raw/                      # Original training CSV
│   └── db/retraining.db          # Uploaded batches (created on first upload)
├── scripts/
│   └── build_notebook.py         # Rebuilds the notebook + baseline model
├── Dockerfile / web/Dockerfile / docker-compose.yml
└── requirements.txt
```

## Setup

### 1. Run locally with Python

```bash
git clone https://github.com/allia-wase/mlop_diabetes_prediction_pipeline.git
cd diabetes-predictor-pipeline

python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# One-time: build the pretrained baseline model (also regenerates the notebook outputs)
python scripts/build_notebook.py

uvicorn api.main:app --reload --port 8000
```

Open http://localhost:8000/docs for the Swagger docs. The trained model ships with the repo, so `/predict` works right away with no training needed.

### 2. Run the frontend

```bash
cd web
npm install
npm run dev        # http://localhost:5173
```

The frontend calls the API at `http://localhost:8000` by default; override with a `VITE_API_URL` env var if needed.

### 3. Run the notebook

```bash
jupyter notebook notebook/model_evaluation.ipynb
```

### 4. Run with Docker

```bash
docker compose up --build
```

- API: http://localhost:8000
- Web app: http://localhost:5173

`data/db` and `models` are mounted as volumes, so uploaded data and retrained models persist across container restarts.

## Using the app

| Feature | How |
|---|---|
| Predict | Dashboard → Predict → fill in the 21-feature form → Submit. Returns the predicted class and probability. |
| Insights | Dashboard → Insights: class balance, BMI distribution by class, and the features most correlated with diabetes status, computed live from the raw dataset. |
| Upload retraining data | Dashboard → Retrain → choose a CSV with the same 21 feature columns + target → Upload. |
| Trigger retraining | Dashboard → Retrain → Retrain model. Fine-tunes the saved model on all unused uploaded batches, re-evaluates on the fixed held-out test set, and shows before/after metrics. |

## API reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check. |
| `POST` | `/predict` | Score a single row of 21 features. |
| `POST` | `/upload` | Save an uploaded CSV batch to the retraining DB. |
| `POST` | `/retrain` | Fine-tune the current model on unused uploaded batches. |
| `GET` | `/upload-history` | List uploaded batches and their retraining status. |
| `GET` | `/model-info` | Current model's live metrics (`metrics.json`). |
| `GET` | `/insights` | Dataset-level stats: class balance, BMI histogram, feature correlations. |

Interactive docs are available at `/docs` once the backend is running.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "HighBP": 1, "HighChol": 1, "CholCheck": 1, "BMI": 32, "Smoker": 1, "Stroke": 0,
  "HeartDiseaseorAttack": 0, "PhysActivity": 0, "Fruits": 0, "Veggies": 1,
  "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 4,
  "MentHlth": 5, "PhysHlth": 10, "DiffWalk": 1, "Sex": 1, "Age": 9, "Education": 4, "Income": 4
}'
```

## How retraining works

The trigger does not train from zero. `retrain()` (`src/train.py`) loads `models/model.pkl` as a pretrained base — the model was constructed with `warm_start=True` in the notebook specifically so this works — evaluates it on the fixed held-out test split to get "before" metrics, fine-tunes it (`model.fit()`, which continues from the existing learned weights rather than reinitializing) on every uploaded batch not yet used for retraining, re-evaluates on that same held-out split to get "after" metrics, overwrites `models/model.pkl` and `models/metrics.json`, and marks the consumed batches as used so they're never trained on twice. Every retraining run (row count, before/after metrics, timestamp) is logged to SQLite (`src/database.py`) and surfaced via `GET /upload-history`.

## Tech stack

Backend and ML: scikit-learn (`MLPClassifier`) · FastAPI · Uvicorn · SQLAlchemy · pandas · NumPy · joblib · Docker.

Frontend: React · Vite · Recharts (dataset/model charts on the Insights page). Nginx serves the built SPA in the Docker image; the dev server proxies to the API directly.

## Data attribution

Diabetes Health Indicators Dataset, compiled by Alex Teboul from the CDC's 2015 Behavioral Risk Factor Surveillance System (BRFSS), distributed via Kaggle. Used here for education, not for clinical use.
