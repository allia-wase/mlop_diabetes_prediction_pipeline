import { useState } from "react";
import { api } from "../api";

const BINARY_FIELDS = [
  ["HighBP", "High blood pressure"],
  ["HighChol", "High cholesterol"],
  ["CholCheck", "Cholesterol checked in last 5 years"],
  ["Smoker", "Smoked 100+ cigarettes in lifetime"],
  ["Stroke", "Ever had a stroke"],
  ["HeartDiseaseorAttack", "Coronary heart disease or heart attack"],
  ["PhysActivity", "Physical activity in last 30 days"],
  ["Fruits", "Eats fruit 1+ times/day"],
  ["Veggies", "Eats vegetables 1+ times/day"],
  ["HvyAlcoholConsump", "Heavy alcohol consumption"],
  ["AnyHealthcare", "Has healthcare coverage"],
  ["NoDocbcCost", "Skipped doctor visit due to cost"],
  ["DiffWalk", "Difficulty walking/climbing stairs"],
];

const AGE_LABELS = [
  "18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59",
  "60-64", "65-69", "70-74", "75-79", "80+",
];

const initialState = {
  HighBP: 0, HighChol: 0, CholCheck: 1, BMI: 27, Smoker: 0, Stroke: 0,
  HeartDiseaseorAttack: 0, PhysActivity: 1, Fruits: 1, Veggies: 1,
  HvyAlcoholConsump: 0, AnyHealthcare: 1, NoDocbcCost: 0, GenHlth: 3,
  MentHlth: 0, PhysHlth: 0, DiffWalk: 0, Sex: 1, Age: 5, Education: 5, Income: 6,
};

export default function Predict() {
  const [form, setForm] = useState(initialState);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  const setField = (name, value) => setForm((f) => ({ ...f, [name]: value }));

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const payload = Object.fromEntries(
        Object.entries(form).map(([k, v]) => [k, Number(v)]),
      );
      const { data } = await api.post("/predict", payload);
      setResult(data);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <h1>Predict diabetes risk</h1>
      <p>Enter a patient's health indicators to get a prediction from the current model.</p>

      {error && <div className="error-box">{error}</div>}

      <form onSubmit={handleSubmit}>
        <div className="card">
          <h3>Numeric &amp; ordinal indicators</h3>
          <div className="grid-3">
            <div className="field">
              <label>BMI</label>
              <input
                type="number"
                min="10" max="100" step="0.1"
                value={form.BMI}
                onChange={(e) => setField("BMI", e.target.value)}
              />
            </div>
            <div className="field">
              <label>General health (1=excellent, 5=poor)</label>
              <select value={form.GenHlth} onChange={(e) => setField("GenHlth", e.target.value)}>
                {[1, 2, 3, 4, 5].map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field">
              <label>Sex</label>
              <select value={form.Sex} onChange={(e) => setField("Sex", e.target.value)}>
                <option value={1}>Male</option>
                <option value={0}>Female</option>
              </select>
            </div>
            <div className="field">
              <label>Age bracket</label>
              <select value={form.Age} onChange={(e) => setField("Age", e.target.value)}>
                {AGE_LABELS.map((label, i) => (
                  <option key={label} value={i + 1}>{label}</option>
                ))}
              </select>
            </div>
            <div className="field">
              <label>Education level (1=none, 6=college grad)</label>
              <select value={form.Education} onChange={(e) => setField("Education", e.target.value)}>
                {[1, 2, 3, 4, 5, 6].map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field">
              <label>Income level (1=lowest, 8=highest)</label>
              <select value={form.Income} onChange={(e) => setField("Income", e.target.value)}>
                {[1, 2, 3, 4, 5, 6, 7, 8].map((v) => <option key={v} value={v}>{v}</option>)}
              </select>
            </div>
            <div className="field">
              <label>Days of poor mental health (past 30)</label>
              <input
                type="number" min="0" max="30"
                value={form.MentHlth}
                onChange={(e) => setField("MentHlth", e.target.value)}
              />
            </div>
            <div className="field">
              <label>Days of poor physical health (past 30)</label>
              <input
                type="number" min="0" max="30"
                value={form.PhysHlth}
                onChange={(e) => setField("PhysHlth", e.target.value)}
              />
            </div>
          </div>
        </div>

        <div className="card">
          <h3>Binary indicators</h3>
          {BINARY_FIELDS.map(([name, label]) => (
            <div className="checkbox-row" key={name}>
              <input
                type="checkbox"
                id={name}
                checked={!!Number(form[name])}
                onChange={(e) => setField(name, e.target.checked ? 1 : 0)}
              />
              <label htmlFor={name}>{label}</label>
            </div>
          ))}
        </div>

        <button className="primary" type="submit" disabled={loading}>
          {loading ? "Predicting..." : "Predict"}
        </button>
      </form>

      {result && (
        <div className={`result-banner ${result.prediction === 1 ? "positive" : "negative"}`}>
          <div>
            <div className="result-label">{result.label}</div>
            <div className="result-prob">
              Probability of diabetes: {(result.probability_diabetes * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
