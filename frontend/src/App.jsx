import { Activity, BarChart3, FileText, ImageUp, Loader2, Play, UploadCloud } from "lucide-react";
import React, { useMemo, useState } from "react";
import BacktestResults from "./components/BacktestResults.jsx";
import CandleTable from "./components/CandleTable.jsx";
import MetricCard from "./components/MetricCard.jsx";
import PredictionCard from "./components/PredictionCard.jsx";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

export default function App() {
  const [csvFile, setCsvFile] = useState(null);
  const [imageFile, setImageFile] = useState(null);
  const [threshold, setThreshold] = useState(0.65);
  const [busy, setBusy] = useState("");
  const [message, setMessage] = useState("");
  const [candles, setCandles] = useState([]);
  const [prediction, setPrediction] = useState(null);
  const [trainingReport, setTrainingReport] = useState(null);
  const [backtest, setBacktest] = useState(null);

  const stats = useMemo(() => {
    const green = candles.filter((c) => c.candle_color === "GREEN").length;
    const red = candles.filter((c) => c.candle_color === "RED").length;
    return { green, red, total: candles.length };
  }, [candles]);

  async function submit(endpoint, file, label) {
    if (!file) {
      setMessage(`Choose a ${label} file first.`);
      return null;
    }
    setBusy(endpoint);
    setMessage("");
    const form = new FormData();
    form.append("file", file);
    form.append("confidence_threshold", String(threshold));
    try {
      const response = await fetch(`${API_BASE}${endpoint}`, { method: "POST", body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Request failed");
      return data;
    } catch (error) {
      setMessage(error.message);
      return null;
    } finally {
      setBusy("");
    }
  }

  async function analyzeCsv() {
    const data = await submit("/analyze-csv", csvFile, "CSV");
    if (!data) return;
    setCandles(data.candles || []);
    setPrediction(data.prediction);
    setMessage(data.warning);
  }

  async function trainCsv() {
    const data = await submit("/train", csvFile, "CSV");
    if (!data) return;
    setTrainingReport(data);
    setMessage(`Saved ${data.model_name} with ${data.trained_rows} train rows and ${data.tested_rows} test rows.`);
  }

  async function predictCsv() {
    const data = await submit("/predict-csv", csvFile, "CSV");
    if (!data) return;
    setCandles(data.candles || []);
    setPrediction(data);
    setMessage(data.warning);
  }

  async function backtestCsv() {
    const data = await submit("/backtest", csvFile, "CSV");
    if (!data) return;
    setBacktest(data);
    setMessage(data.warning);
  }

  async function detectImage() {
    const data = await submit("/detect-image", imageFile, "image");
    if (!data) return;
    setCandles(data.candles || []);
    setPrediction(data.prediction);
    setMessage(data.warning);
  }

  return (
    <main className="min-h-screen bg-ink">
      <header className="border-b border-line bg-panel/85">
        <div className="mx-auto flex max-w-7xl flex-col gap-4 px-5 py-5 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="flex items-center gap-3">
              <Activity className="h-7 w-7 text-mint" />
              <h1 className="text-2xl font-bold">Trading Candle Predictor</h1>
            </div>
            <p className="mt-1 max-w-3xl text-sm text-slate-400">
              1-minute candle classification, probabilistic next-candle direction, and historical backtesting for research.
            </p>
          </div>
          <div className="rounded-lg border border-amber/40 bg-amber/10 px-4 py-3 text-sm text-amber">
            Paper trading only. No guaranteed signals.
          </div>
        </div>
      </header>

      <div className="mx-auto grid max-w-7xl gap-5 px-5 py-6 xl:grid-cols-[360px_1fr]">
        <aside className="space-y-5">
          <section className="rounded-lg border border-line bg-panel p-5 candle-shadow">
            <h2 className="mb-4 flex items-center gap-2 text-base font-semibold">
              <UploadCloud className="h-5 w-5 text-mint" />
              Data Input
            </h2>
            <label className="block text-sm text-slate-300">OHLC CSV</label>
            <input
              className="mt-2 w-full rounded-md border border-line bg-panelSoft p-2 text-sm"
              type="file"
              accept=".csv,text/csv"
              onChange={(event) => setCsvFile(event.target.files?.[0] || null)}
            />
            <div className="mt-4 grid grid-cols-2 gap-2">
              <ActionButton icon={FileText} label="Analyze" busy={busy === "/analyze-csv"} onClick={analyzeCsv} />
              <ActionButton icon={Play} label="Train" busy={busy === "/train"} onClick={trainCsv} />
              <ActionButton icon={Activity} label="Predict" busy={busy === "/predict-csv"} onClick={predictCsv} />
              <ActionButton icon={BarChart3} label="Backtest" busy={busy === "/backtest"} onClick={backtestCsv} />
            </div>

            <div className="mt-5 border-t border-line pt-5">
              <label className="block text-sm text-slate-300">Screenshot</label>
              <input
                className="mt-2 w-full rounded-md border border-line bg-panelSoft p-2 text-sm"
                type="file"
                accept="image/*"
                onChange={(event) => setImageFile(event.target.files?.[0] || null)}
              />
              <button
                className="mt-3 flex h-10 w-full items-center justify-center gap-2 rounded-md bg-mint px-3 text-sm font-semibold text-ink hover:bg-mint/90 disabled:opacity-60"
                onClick={detectImage}
                disabled={busy === "/detect-image"}
              >
                {busy === "/detect-image" ? <Loader2 className="h-4 w-4 animate-spin" /> : <ImageUp className="h-4 w-4" />}
                Detect Image
              </button>
            </div>

            <div className="mt-5">
              <label className="flex items-center justify-between text-sm text-slate-300">
                Confidence threshold
                <span className="font-semibold text-white">{Math.round(threshold * 100)}%</span>
              </label>
              <input
                className="mt-2 w-full accent-mint"
                type="range"
                min="0.55"
                max="0.8"
                step="0.01"
                value={threshold}
                onChange={(event) => setThreshold(Number(event.target.value))}
              />
            </div>
          </section>

          <PredictionCard prediction={prediction} />
        </aside>

        <section className="space-y-5">
          <div className="grid gap-3 md:grid-cols-4">
            <MetricCard label="Candles" value={stats.total} />
            <MetricCard label="Green" value={stats.green} tone="green" />
            <MetricCard label="Red" value={stats.red} tone="red" />
            <MetricCard label="Threshold" value={`${Math.round(threshold * 100)}%`} tone="amber" />
          </div>

          {message && <div className="rounded-lg border border-line bg-panelSoft px-4 py-3 text-sm text-slate-300">{message}</div>}

          {trainingReport && <TrainingReport report={trainingReport} />}
          <BacktestResults result={backtest} />
          <CandleTable rows={candles} />
        </section>
      </div>
    </main>
  );
}

function ActionButton({ icon: Icon, label, busy, onClick }) {
  return (
    <button
      className="flex h-10 items-center justify-center gap-2 rounded-md border border-line bg-panelSoft px-3 text-sm font-semibold text-slate-100 hover:border-mint hover:text-mint disabled:opacity-60"
      onClick={onClick}
      disabled={busy}
      title={label}
    >
      {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Icon className="h-4 w-4" />}
      {label}
    </button>
  );
}

function TrainingReport({ report }) {
  return (
    <section className="rounded-lg border border-line bg-panel p-5 candle-shadow">
      <div className="mb-4 flex items-center justify-between gap-4">
        <h2 className="text-base font-semibold">Training Report</h2>
        <span className="text-sm text-mint">{report.model_name}</span>
      </div>
      <div className="grid gap-3 md:grid-cols-4">
        <MetricCard label="Train Rows" value={report.trained_rows} />
        <MetricCard label="Test Rows" value={report.tested_rows} />
        <MetricCard label="Accuracy" value={`${Math.round(report.evaluation.accuracy * 100)}%`} tone="green" />
        <MetricCard label="F1 Macro" value={`${Math.round(report.evaluation.f1_macro * 100)}%`} tone="amber" />
      </div>
      <div className="mt-4 overflow-auto rounded-lg bg-panelSoft">
        <table className="w-full min-w-[680px] text-sm">
          <thead className="text-xs uppercase text-slate-400">
            <tr>
              <th className="px-3 py-3 text-left">Model</th>
              <th className="px-3 py-3 text-right">Walk-forward</th>
              <th className="px-3 py-3 text-right">Accuracy</th>
              <th className="px-3 py-3 text-right">Precision</th>
              <th className="px-3 py-3 text-right">Recall</th>
              <th className="px-3 py-3 text-right">F1</th>
            </tr>
          </thead>
          <tbody>
            {report.model_reports.map((row) => (
              <tr key={row.model_name} className="border-t border-line">
                <td className="px-3 py-3">{row.model_name}</td>
                <td className="px-3 py-3 text-right">{pct(row.walk_forward_accuracy)}</td>
                <td className="px-3 py-3 text-right">{pct(row.accuracy)}</td>
                <td className="px-3 py-3 text-right">{pct(row.precision_macro)}</td>
                <td className="px-3 py-3 text-right">{pct(row.recall_macro)}</td>
                <td className="px-3 py-3 text-right">{pct(row.f1_macro)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function pct(value) {
  return value === null || value === undefined ? "-" : `${Math.round(value * 100)}%`;
}
