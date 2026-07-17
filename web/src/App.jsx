import { NavLink, Route, Routes } from "react-router-dom";
import Predict from "./pages/Predict.jsx";
import Retrain from "./pages/Retrain.jsx";
import Insights from "./pages/Insights.jsx";
import "./App.css";

function App() {
  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">Diabetes Risk Predictor</div>
        <nav>
          <NavLink to="/" end className={({ isActive }) => (isActive ? "active" : "")}>
            Predict
          </NavLink>
          <NavLink to="/retrain" className={({ isActive }) => (isActive ? "active" : "")}>
            Upload &amp; Retrain
          </NavLink>
          <NavLink to="/insights" className={({ isActive }) => (isActive ? "active" : "")}>
            Insights
          </NavLink>
        </nav>
      </header>

      <main className="content">
        <Routes>
          <Route path="/" element={<Predict />} />
          <Route path="/retrain" element={<Retrain />} />
          <Route path="/insights" element={<Insights />} />
        </Routes>
      </main>
    </div>
  );
}

export default App;
