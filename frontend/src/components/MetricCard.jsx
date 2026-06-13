import React from "react";

export default function MetricCard({ label, value, tone = "neutral" }) {
  const toneClass = {
    green: "text-mint",
    red: "text-coral",
    amber: "text-amber",
    neutral: "text-white",
  }[tone];

  return (
    <div className="rounded-lg border border-line bg-panelSoft px-4 py-3">
      <div className="text-xs uppercase tracking-wide text-slate-400">{label}</div>
      <div className={`mt-1 text-2xl font-semibold ${toneClass}`}>{value}</div>
    </div>
  );
}
