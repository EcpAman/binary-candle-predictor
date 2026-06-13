import React from "react";

export default function CandleTable({ rows = [] }) {
  const visible = rows.slice(-80).reverse();
  return (
    <section className="rounded-lg border border-line bg-panel candle-shadow">
      <div className="flex items-center justify-between border-b border-line px-5 py-4">
        <h2 className="text-base font-semibold">Detected Candles</h2>
        <span className="text-sm text-slate-400">{rows.length} rows</span>
      </div>
      <div className="max-h-[520px] overflow-auto">
        <table className="w-full min-w-[980px] text-left text-sm">
          <thead className="sticky top-0 bg-panelSoft text-xs uppercase tracking-wide text-slate-400">
            <tr>
              <th className="px-4 py-3">Time</th>
              <th className="px-4 py-3">O</th>
              <th className="px-4 py-3">H</th>
              <th className="px-4 py-3">L</th>
              <th className="px-4 py-3">C</th>
              <th className="px-4 py-3">Color</th>
              <th className="px-4 py-3">Type</th>
              <th className="px-4 py-3">Trend</th>
              <th className="px-4 py-3">Zone</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((row, index) => (
              <tr key={`${row.timestamp}-${index}`} className="border-t border-line/70 hover:bg-panelSoft/70">
                <td className="whitespace-nowrap px-4 py-3 text-slate-300">{String(row.timestamp).replace("T", " ").replace("+00:00", "")}</td>
                <td className="px-4 py-3">{row.open}</td>
                <td className="px-4 py-3">{row.high}</td>
                <td className="px-4 py-3">{row.low}</td>
                <td className="px-4 py-3">{row.close}</td>
                <td className={`px-4 py-3 font-semibold ${row.candle_color === "GREEN" ? "text-mint" : row.candle_color === "RED" ? "text-coral" : "text-amber"}`}>
                  {row.candle_color}
                </td>
                <td className="px-4 py-3">{row.candle_type}</td>
                <td className="px-4 py-3">{row.trend_context}</td>
                <td className="px-4 py-3">{row.support_resistance_zone}</td>
              </tr>
            ))}
            {!visible.length && (
              <tr>
                <td colSpan="9" className="px-4 py-12 text-center text-slate-500">
                  No candles loaded yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
