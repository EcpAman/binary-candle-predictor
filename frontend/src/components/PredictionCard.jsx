import { AlertTriangle, ShieldCheck } from "lucide-react";
import React from "react";

export default function PredictionCard({ prediction }) {
  const data = prediction || {
    prediction: "NO TRADE",
    confidence: 0,
    reason: "Upload data or train a model to generate a probabilistic prediction.",
    filters: ["waiting_for_input"],
  };

  const tone =
    data.prediction === "GREEN"
      ? "border-mint text-mint"
      : data.prediction === "RED"
        ? "border-coral text-coral"
        : "border-amber text-amber";

  return (
    <section className="rounded-lg border border-line bg-panel p-5 candle-shadow">
      <div className="flex items-start justify-between gap-4">
        <div>
          <div className="text-xs uppercase tracking-wide text-slate-400">Next Candle Prediction</div>
          <div className={`mt-2 inline-flex min-w-32 items-center justify-center rounded-md border px-4 py-2 text-2xl font-bold ${tone}`}>
            {data.prediction}
          </div>
        </div>
        <ShieldCheck className="h-6 w-6 text-slate-400" />
      </div>

      <div className="mt-4 grid gap-3 sm:grid-cols-2">
        <div className="rounded-lg bg-panelSoft p-3">
          <div className="text-xs uppercase tracking-wide text-slate-400">Confidence</div>
          <div className="mt-1 text-xl font-semibold">{Math.round((data.confidence || 0) * 100)}%</div>
        </div>
        <div className="rounded-lg bg-panelSoft p-3">
          <div className="text-xs uppercase tracking-wide text-slate-400">Filters</div>
          <div className="mt-1 text-sm text-slate-200">{data.filters?.length ? data.filters.join(", ") : "none"}</div>
        </div>
      </div>

      <p className="mt-4 text-sm leading-6 text-slate-300">{data.reason}</p>
      <div className="mt-4 flex gap-2 rounded-lg border border-amber/40 bg-amber/10 p-3 text-sm text-amber">
        <AlertTriangle className="mt-0.5 h-4 w-4 flex-none" />
        <span>This is not financial advice. Use only for study and paper trading.</span>
      </div>
    </section>
  );
}
