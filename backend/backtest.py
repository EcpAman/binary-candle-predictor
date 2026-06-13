from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix

from feature_engineering import build_supervised_dataset


def run_backtest(df: pd.DataFrame, bundle: dict[str, Any], confidence_threshold: float = 0.65) -> dict[str, Any]:
    window_size = int(bundle.get("window_size", 20))
    X, y, context = build_supervised_dataset(df, window_size=window_size)
    model = bundle["model"]

    if len(X) < 30:
        raise ValueError("Backtesting requires at least 50 raw candles.")

    probabilities = model.predict_proba(X)
    classes = list(model.classes_)
    predictions = model.predict(X)

    trades: list[dict[str, Any]] = []
    wins = losses = 0
    current_win_streak = current_loss_streak = 0
    longest_win_streak = longest_loss_streak = 0
    stopped_after_losses = False

    for i, pred in enumerate(predictions):
        proba_map = {str(cls): float(probabilities[i][idx]) for idx, cls in enumerate(classes)}
        confidence = proba_map.get(str(pred), 0.0)
        filters = _backtest_filters(X.iloc[i], context.iloc[i], confidence, confidence_threshold)

        decision = str(pred) if not filters and not stopped_after_losses else "NO TRADE"
        result = "SKIPPED"
        if decision != "NO TRADE":
            if decision == y.iloc[i]:
                wins += 1
                current_win_streak += 1
                current_loss_streak = 0
                result = "WIN"
            else:
                losses += 1
                current_loss_streak += 1
                current_win_streak = 0
                result = "LOSS"

            longest_win_streak = max(longest_win_streak, current_win_streak)
            longest_loss_streak = max(longest_loss_streak, current_loss_streak)
            if current_loss_streak >= 2:
                stopped_after_losses = True

        trades.append(
            {
                "timestamp": context.iloc[i]["timestamp"],
                "prediction": decision,
                "raw_prediction": str(pred),
                "actual": str(y.iloc[i]),
                "confidence": round(confidence, 4),
                "result": result,
                "filters": filters,
                "trend_context": context.iloc[i]["trend_context"],
                "candle_type": context.iloc[i]["candle_type"],
                "volatility_bucket": _volatility_bucket(float(context.iloc[i]["volatility_score"])),
            }
        )

    model_accuracy = float(accuracy_score(y, predictions))
    actionable = [t for t in trades if t["result"] in {"WIN", "LOSS"}]
    actionable_accuracy = wins / len(actionable) if actionable else 0.0

    return {
        "total_predictions": len(trades),
        "actionable_predictions": len(actionable),
        "skipped_predictions": len(trades) - len(actionable),
        "raw_model_accuracy": round(model_accuracy, 4),
        "filtered_accuracy": round(actionable_accuracy, 4),
        "wins": wins,
        "losses": losses,
        "longest_winning_streak": longest_win_streak,
        "longest_losing_streak": longest_loss_streak,
        "better_than_random_50": model_accuracy > 0.5,
        "confusion_matrix": _confusion_payload(y, predictions),
        "performance_by_market_condition": _group_performance(trades, "trend_context"),
        "performance_by_candle_pattern": _group_performance(trades, "candle_type"),
        "performance_by_volatility": _group_performance(trades, "volatility_bucket"),
        "paper_trading_rules": [
            "No trade when confidence is below threshold.",
            "No trade during sideways or unclear zones.",
            "No trade when candle range is too small or volatility spikes.",
            "Paper trading mode by default.",
            "Stop simulation after 2 consecutive losses.",
            "Maximum 3 trades per manual session is recommended in the app warning.",
        ],
        "recent_trades": trades[-50:],
        "warning": "Backtests are historical simulations only and do not guarantee future results.",
    }


def _backtest_filters(row: pd.Series, context: pd.Series, confidence: float, threshold: float) -> list[str]:
    filters: list[str] = []
    if confidence < threshold:
        filters.append("confidence_below_threshold")
    if context.get("trend_context") == "Sideways":
        filters.append("sideways_market")
    if row.get("support_resistance_zone") == "Unclear zone":
        filters.append("unclear_zone")
    volatility = float(row.get("volatility_score", 0) or 0)
    if volatility < 0.08:
        filters.append("range_too_small")
    if volatility > 1.6 or float(context.get("range_zscore", 0) or 0) > 2.5:
        filters.append("large_spike_or_high_volatility")
    return filters


def _confusion_payload(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    labels = ["GREEN", "RED"]
    return {"labels": labels, "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


def _group_performance(trades: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    buckets: dict[str, dict[str, int]] = {}
    for trade in trades:
        key = str(trade[field])
        if key not in buckets:
            buckets[key] = {"wins": 0, "losses": 0, "skipped": 0}
        if trade["result"] == "WIN":
            buckets[key]["wins"] += 1
        elif trade["result"] == "LOSS":
            buckets[key]["losses"] += 1
        else:
            buckets[key]["skipped"] += 1

    output = []
    for key, values in sorted(buckets.items()):
        total = values["wins"] + values["losses"]
        output.append(
            {
                "group": key,
                "wins": values["wins"],
                "losses": values["losses"],
                "skipped": values["skipped"],
                "accuracy": round(values["wins"] / total, 4) if total else None,
            }
        )
    return output


def _volatility_bucket(value: float) -> str:
    if value < 0.25:
        return "low volatility"
    if value > 0.9:
        return "high volatility"
    return "normal volatility"
