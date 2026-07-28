# Video Demo Script — Screen / Say Layout

Camera on. Target runtime: ~5 minutes. Covers prediction + retraining
(required), plus notebook and insights (extra credit on other criteria).

**Before recording:** `docker compose up --build` (or backend + frontend
locally), confirm http://localhost:5173 loads. Have `notebook/model_evaluation.ipynb`
already open in another tab/window so you don't wait on Jupyter to launch.

---

## 1. Intro — 20-30s

**SCREEN:** Your face on camera, optionally cut to the repo folder structure
or GitHub repo page for 5-10s.

**SAY:**
> "Hi, I'm [name]. This is a diabetes risk prediction pipeline built on the
> CDC BRFSS2015 Diabetes Health Indicators dataset. It has three pieces: a
> FastAPI backend, a React dashboard, and a retraining pipeline that lets
> the model be fine-tuned on newly uploaded data. Let me walk through it."

---

## 2. Model evaluation notebook — 30-40s

**SCREEN:** `notebook/model_evaluation.ipynb` open in Jupyter/VS Code.
Scroll to the printed metrics cell, then the confusion matrix plot, then the
loss curve. Don't re-run cells — showing executed output is enough.

**SAY:**
> "The model is an MLPClassifier trained with the Adam optimizer, L2
> regularization, early stopping, and hyperparameter tuning via grid
> search. It's evaluated on six metrics — accuracy, F1, precision, recall,
> ROC-AUC, and log loss."

---

## 3. Prediction demo — 60-90s

**SCREEN:** Browser → **Predict** page (http://localhost:5173).

**Pass 1 — high-risk profile.** Fill in:

| Field | Value |
|---|---|
| BMI | 32 |
| General health | 4 |
| Sex | Female |
| Age bracket | 60-64 |
| Education | 4 |
| Income | 3 |
| Days poor mental health | 5 |
| Days poor physical health | 10 |
| Check | High BP, High cholesterol, Cholesterol checked, Smoker, Veggies, Has healthcare, Difficulty walking |
| Leave unchecked | everything else |

Click **Predict** → screen shows the result.

**SAY:**
> "This profile — high BP, high cholesterol, obese BMI, poor general
> health — comes back as *Diabetes*, with an 83% probability. That matches
> what we'd expect clinically."

**Pass 2 — low-risk profile.** Clear the form, fill in:

| Field | Value |
|---|---|
| BMI | 21 |
| General health | 1 |
| Sex | Male |
| Age bracket | 30-34 |
| Education | 6 |
| Income | 8 |
| Days poor mental health | 0 |
| Days poor physical health | 0 |
| Check | Cholesterol checked, Physical activity, Fruits, Veggies, Has healthcare |
| Leave unchecked | everything else |

Click **Predict** → screen shows the result.

**SAY:**
> "And a healthy, active profile comes back *No diabetes* at under 1%
> probability. So the model is actually discriminating on the inputs, not
> just returning a fixed answer."

---

## 4. Retraining demo — 90-120s

**SCREEN:** Browser → **Upload & Retrain** page.

**SAY:**
> "Now let's retrain the model on new data. This CSV has 300 rows sampled
> from the dataset that the model hasn't specifically fine-tuned on yet."

**SCREEN:** Click the upload dropzone → select `data/demo_retrain_sample.csv`
→ click **Upload**. Point cursor at the confirmation message and the new row
in the **Upload history** table showing status "pending".

**SAY:**
> "That's saved to the database — not used for training yet. Now I'll
> trigger retraining."

**SCREEN:** Click **Retrain model**. Once it finishes, point at the
before/after metrics comparison (accuracy, F1, precision, recall, ROC-AUC,
log loss with up/down arrows), then at the Upload history table where the
batch now shows "used".

**SAY:**
> "This loads the current saved model, preprocesses the uploaded rows with
> the same scaler used at training time, and fine-tunes the existing model
> — it's not training from scratch, it's continuing from the pretrained
> weights. Here's the before/after comparison."

---

## 5. Insights dashboard — 20-30s

**SCREEN:** Browser → **Insights** page. Scroll through: class balance
chart, BMI distribution by outcome, feature correlation chart.

**SAY:**
> "Finally, the insights page shows the current model's live accuracy and
> ROC-AUC, plus dataset visualizations — class balance, BMI distribution by
> outcome, and which features correlate most strongly with diabetes risk,
> like general health and high blood pressure."

---

## 6. Wrap-up — 10-15s

**SCREEN:** Back to your face on camera, or a final shot of the dashboard.

**SAY:**
> "That's the full pipeline — prediction, upload, retraining, and
> insights, all Dockerized and running through a FastAPI backend and React
> frontend. Thanks for watching."

---

## Reset checklist before recording (do this once, right before hitting record)

1. `python scripts/build_notebook.py` — resets the model to baseline.
2. Delete `data/db/retraining.db` if it exists — clears prior upload/retrain
   history so the before/after numbers are clean.
3. `docker compose up --build` (or run backend + frontend locally) and
   confirm http://localhost:5173 loads before you start talking.
