# Video Demo Script

Camera on. Total runtime target: ~4-5 minutes. Rubric needs a clear demo of
both **prediction** and **retraining** — this script hits both plus a quick
look at the notebook and insights for extra credit on the other two criteria.

Before recording: `docker compose up --build` (or run backend + frontend
locally), confirm http://localhost:5173 loads.

---

## 1. Intro (20-30s)

> "Hi, I'm [name]. This is a diabetes risk prediction pipeline built on the
> CDC BRFSS2015 Diabetes Health Indicators dataset. It has three pieces: a
> FastAPI backend, a React dashboard, and a retraining pipeline that lets
> the model be fine-tuned on newly uploaded data. Let me walk through it."

Briefly show the folder structure or GitHub repo page (optional, 5-10s).

---

## 2. Model evaluation notebook (30-40s)

Open `notebook/model_evaluation.ipynb` in Jupyter/VS Code, scroll through:

> "The model is an MLPClassifier trained with the Adam optimizer, L2
> regularization, early stopping, and hyperparameter tuning via grid
> search. It's evaluated on six metrics — here's accuracy, F1, precision,
> recall, ROC-AUC, and log loss, plus the confusion matrix and loss curve."

Point at the printed metrics cell and the confusion matrix plot. No need to
re-run it live — showing the executed outputs is enough.

---

## 3. Prediction demo (60-90s)

Switch to the browser, **Predict** page (http://localhost:5173).

**High-risk example** — fill in:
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
| Checked: High BP, High cholesterol, Cholesterol checked, Smoker, Veggies, Has healthcare, Difficulty walking | — |
| Unchecked: everything else | — |

Click **Predict**.

> "This profile — high BP, high cholesterol, obese BMI, poor general
> health — comes back as *Diabetes*, with an 83% probability. That matches
> what we'd expect clinically."

**Low-risk example** — clear the form and fill in:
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
| Checked: Cholesterol checked, Physical activity, Fruits, Veggies, Has healthcare | — |
| Unchecked: everything else | — |

Click **Predict**.

> "And a healthy, active profile comes back *No diabetes* at under 1%
> probability. So the model is actually discriminating on the inputs, not
> just returning a fixed answer."

---

## 4. Retraining demo (90-120s)

Switch to **Upload & Retrain** page.

> "Now let's retrain the model on new data. This CSV has 300 rows sampled
> from the dataset that the model hasn't specifically trained a fine-tuning
> pass on yet."

- Click the upload dropzone, select `data/demo_retrain_sample.csv`
  (already prepared in the project root), click **Upload**.
- Point out the confirmation message and the new row in the **Upload
  history** table showing status "pending".

> "That's saved to the database — not used for training yet. Now I'll
> trigger retraining."

- Click **Retrain model**.

> "This loads the current saved model, preprocesses the uploaded rows with
> the same scaler used at training time, and fine-tunes the existing model
> — it's not training from scratch, it's continuing from the pretrained
> weights. Here's the before/after comparison."

- Point at the metrics comparison (accuracy, F1, precision, recall,
  ROC-AUC, log loss with up/down arrows).
- Point at the Upload history table — the batch now shows "used".

---

## 5. Insights dashboard (20-30s)

Switch to **Insights** page.

> "Finally, the insights page shows the current model's live accuracy and
> ROC-AUC, plus some dataset visualizations — class balance, BMI
> distribution by outcome, and which features correlate most strongly with
> diabetes risk, like general health and high blood pressure."

Scroll through the charts briefly.

---

## 6. Wrap-up (10-15s)

> "That's the full pipeline — prediction, upload, retraining, and
> insights, all Dockerized and running through a FastAPI backend and React
> frontend. Thanks for watching."

---

## Notes

- If a take goes wrong on the retrain step, re-run
  `python scripts/build_notebook.py` to reset the model to baseline and
  delete `data/db/retraining.db` before re-recording, so the before/after
  numbers stay clean.
- `data/demo_retrain_sample.csv` is a fixed 300-row sample (seeded) so the
  before/after metrics shown here are reproducible if you rehearse first.
