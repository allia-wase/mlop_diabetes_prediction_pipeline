import { useEffect, useState } from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend,
  ResponsiveContainer, PieChart, Pie, Cell,
} from "recharts";
import { api } from "../api";

const COLORS = ["#2563eb", "#dc2626"];

export default function Insights() {
  const [insights, setInsights] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    Promise.all([
      api.get("/insights").then((r) => r.data),
      api.get("/model-info").then((r) => r.data).catch(() => null),
    ])
      .then(([ins, mi]) => {
        setInsights(ins);
        setModelInfo(mi);
      })
      .catch((err) => setError(err.response?.data?.detail || err.message));
  }, []);

  if (error) return <div className="error-box">{error}</div>;
  if (!insights) return <p>Loading insights…</p>;

  const classPie = [
    { name: "No diabetes", value: insights.class_balance.no_diabetes },
    { name: "Diabetes", value: insights.class_balance.diabetes },
  ];

  const featureMeansData = Object.entries(insights.feature_means_by_class).map(([cls, vals]) => ({
    class: cls === "0.0" || cls === "0" ? "No diabetes" : "Diabetes",
    ...vals,
  }));

  return (
    <div>
      <h1>Dataset &amp; model insights</h1>
      <p>CDC BRFSS2015 Diabetes Health Indicators — {insights.n_rows.toLocaleString()} rows.</p>

      <div className="grid-3" style={{ marginBottom: 24 }}>
        <div className="stat-tile">
          <div className="value">{insights.n_rows.toLocaleString()}</div>
          <div className="label">Training rows</div>
        </div>
        {modelInfo && (
          <>
            <div className="stat-tile">
              <div className="value">{(modelInfo.accuracy * 100).toFixed(1)}%</div>
              <div className="label">Current accuracy</div>
            </div>
            <div className="stat-tile">
              <div className="value">{modelInfo.roc_auc.toFixed(3)}</div>
              <div className="label">Current ROC-AUC</div>
            </div>
          </>
        )}
      </div>

      <div className="card">
        <h3>Class balance</h3>
        <ResponsiveContainer width="100%" height={260}>
          <PieChart>
            <Pie data={classPie} dataKey="value" nameKey="name" outerRadius={90} label>
              {classPie.map((_, i) => <Cell key={i} fill={COLORS[i]} />)}
            </Pie>
            <Tooltip />
            <Legend />
          </PieChart>
        </ResponsiveContainer>
      </div>

      <div className="card">
        <h3>BMI distribution by class</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={insights.bmi_histogram}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="range" tick={{ fontSize: 11 }} />
            <YAxis />
            <Tooltip />
            <Legend />
            <Bar dataKey="no_diabetes" name="No diabetes" fill={COLORS[0]} />
            <Bar dataKey="diabetes" name="Diabetes" fill={COLORS[1]} />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="card">
        <h3>Features most correlated with diabetes</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={insights.correlation_with_target} layout="vertical" margin={{ left: 40 }}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis type="number" domain={[-0.5, 0.5]} />
            <YAxis dataKey="feature" type="category" width={140} tick={{ fontSize: 12 }} />
            <Tooltip />
            <Bar dataKey="correlation" fill="#2563eb" />
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="card">
        <h3>Risk-factor prevalence by class</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={featureMeansData}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="class" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Bar dataKey="HighBP" name="High BP" fill="#2563eb" />
            <Bar dataKey="HighChol" name="High cholesterol" fill="#7c3aed" />
            <Bar dataKey="PhysActivity" name="Physically active" fill="#16a34a" />
            <Bar dataKey="DiffWalk" name="Difficulty walking" fill="#dc2626" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
