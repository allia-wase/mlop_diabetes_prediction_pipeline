import { useEffect, useState } from "react";
import { api } from "../api";

const METRIC_LABELS = {
  accuracy: "Accuracy",
  f1_score: "F1 score",
  precision: "Precision",
  recall: "Recall",
  roc_auc: "ROC-AUC",
  log_loss: "Log loss",
};

export default function Retrain() {
  const [file, setFile] = useState(null);
  const [uploadResult, setUploadResult] = useState(null);
  const [retrainResult, setRetrainResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [retraining, setRetraining] = useState(false);

  const loadHistory = async () => {
    const { data } = await api.get("/upload-history");
    setHistory(data);
  };

  useEffect(() => {
    loadHistory();
  }, []);

  const handleUpload = async (e) => {
    e.preventDefault();
    if (!file) return;
    setUploading(true);
    setError(null);
    setUploadResult(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const { data } = await api.post("/upload", formData, {
        headers: { "Content-Type": "multipart/form-data" },
      });
      setUploadResult(data);
      await loadHistory();
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleRetrain = async () => {
    setRetraining(true);
    setError(null);
    setRetrainResult(null);
    try {
      const { data } = await api.post("/retrain");
      setRetrainResult(data);
      await loadHistory();
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setRetraining(false);
    }
  };

  const pendingCount = history.filter((h) => !h.used_for_retraining).length;

  return (
    <div>
      <h1>Upload data &amp; retrain</h1>
      <p>
        Upload a CSV with the same 22 columns as the training data (21 features +
        <code>Diabetes_binary</code>). It's saved to the database, then "Retrain" fine-tunes
        the current model on every batch that hasn't been used yet.
      </p>

      {error && <div className="error-box">{error}</div>}

      <div className="card">
        <h3>1. Upload CSV</h3>
        <form onSubmit={handleUpload}>
          <div className="dropzone" onClick={() => document.getElementById("file-input").click()}>
            {file ? file.name : "Click to choose a CSV file"}
            <input
              id="file-input"
              type="file"
              accept=".csv"
              style={{ display: "none" }}
              onChange={(e) => setFile(e.target.files[0])}
            />
          </div>
          <button className="primary" type="submit" disabled={!file || uploading}>
            {uploading ? "Uploading..." : "Upload"}
          </button>
        </form>
        {uploadResult && (
          <p style={{ marginTop: 12, color: "var(--success)" }}>
            Saved batch #{uploadResult.batch_id} — {uploadResult.row_count} rows from{" "}
            {uploadResult.filename}
          </p>
        )}
      </div>

      <div className="card">
        <h3>2. Retrain</h3>
        <p>{pendingCount} batch(es) waiting to be used for retraining.</p>
        <button className="primary" onClick={handleRetrain} disabled={retraining || pendingCount === 0}>
          {retraining ? "Retraining..." : "Retrain model"}
        </button>

        {retrainResult && (
          <div style={{ marginTop: 20 }}>
            <h3>Metrics: before vs after ({retrainResult.n_new_rows} new rows)</h3>
            {Object.keys(METRIC_LABELS).map((key) => {
              const before = retrainResult.metrics_before[key];
              const after = retrainResult.metrics_after[key];
              const better = key === "log_loss" ? after < before : after > before;
              return (
                <div className="metric-compare" key={key}>
                  <span style={{ width: 100 }}>{METRIC_LABELS[key]}</span>
                  <span>{before.toFixed(4)}</span>
                  <span className={`arrow ${better ? "up" : "down"}`}>
                    {better ? "↑" : "↓"}
                  </span>
                  <span><strong>{after.toFixed(4)}</strong></span>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="card">
        <h3>Upload history</h3>
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Filename</th>
              <th>Rows</th>
              <th>Uploaded at</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {history.map((h) => (
              <tr key={h.id}>
                <td>{h.id}</td>
                <td>{h.filename}</td>
                <td>{h.row_count}</td>
                <td>{new Date(h.uploaded_at).toLocaleString()}</td>
                <td>
                  <span className={`badge ${h.used_for_retraining ? "used" : "pending"}`}>
                    {h.used_for_retraining ? "used" : "pending"}
                  </span>
                </td>
              </tr>
            ))}
            {history.length === 0 && (
              <tr><td colSpan={5} style={{ color: "var(--text-muted)" }}>No uploads yet.</td></tr>
            )}
          </tbody>
        </table>
      </div>
    </div>
  );
}
