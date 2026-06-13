import React from "react";
import MetricCard from "./MetricCard.jsx";

export default function BacktestResults({ result }) {
  if (!result) {
    return (
      <section className="rounded-lg border border-line bg-panel p-5 text-sm text-slate-400">
        Backtest results will appear after a trained model evaluates historical candles.
      </section>
    );
  }

  return (
    <section className="rounded-lg border border-line bg-panel p-5 candle-shadow">
      <div className="mb-4 flex items-center justify-between gap-4">
        <h2 className="text-base font-semibold">Backtest Report</h2>
        <span className={result.better_than_random_50 ? "text-mint" : "text-amber"}>
          {result.better_than_random_50 ? "Above 50% raw accuracy" : "Not above random 50%"}
        </span>
      </div>
      <div className="grid gap-3 md:grid-cols-4">
        <MetricCard label="Raw Accuracy" value={`${Math.round(result.raw_model_accuracy * 100)}%`} tone="neutral" />
        <MetricCard label="Filtered Accuracy" value={`${Math.round(result.filtered_accuracy * 100)}%`} tone="green" />
        <MetricCard label="Longest Loss" value={result.longest_losing_streak} tone="red" />
        <MetricCard label="Actionable" value={result.actionable_predictions} tone="amber" />
      </div>
      <div className="mt-5 grid gap-4 lg:grid-cols-3">
        <GroupTable title="By Market" rows={result.performance_by_market_condition} />
        <GroupTable title="By Pattern" rows={result.performance_by_candle_pattern} />
        <GroupTable title="By Volatility" rows={result.performance_by_volatility} />
      </div>
    </section>
  );
}

function GroupTable({ title, rows = [] }) {
  return (
    <div className="rounded-lg bg-panelSoft p-3">
      <h3 className="mb-2 text-sm font-semibold">{title}</h3>
      <div className="max-h-56 overflow-auto">
        <table className="w-full text-sm">
          <thead className="text-xs uppercase text-slate-400">
            <tr>
              <th className="py-2 text-left">Group</th>
              <th className="py-2 text-right">Acc</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.group} className="border-t border-line/70">
                <td className="py-2 pr-2 text-slate-300">{row.group}</td>
                <td className="py-2 text-right">{row.accuracy === null ? "-" : `${Math.round(row.accuracy * 100)}%`}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
