from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["timestamp", "open", "high", "low", "close"]


@dataclass(frozen=True)
class ClassificationConfig:
    doji_body_pct: float = 0.10
    marubozu_body_pct: float = 0.80
    small_wick_pct: float = 0.12
    trend_window: int = 8
    sr_window: int = 20


def normalize_ohlc_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize common historical data exports to timestamp/open/high/low/close."""
    if df.empty:
        raise ValueError("CSV contains no rows.")

    normalized = df.copy()
    normalized.columns = [str(c).strip().lower() for c in normalized.columns]

    aliases = {
        "time": "timestamp",
        "date": "timestamp",
        "datetime": "timestamp",
        "o": "open",
        "h": "high",
        "l": "low",
        "c": "close",
        "tick_volume": "volume",
        "ticks": "volume",
    }
    normalized = normalized.rename(columns={c: aliases.get(c, c) for c in normalized.columns})

    missing = [c for c in REQUIRED_COLUMNS if c not in normalized.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    normalized = normalized.loc[:, ~normalized.columns.duplicated()].copy()

    for col in ["open", "high", "low", "close", "volume"]:
        if col in normalized.columns:
            normalized[col] = pd.to_numeric(normalized[col], errors="coerce")

    normalized["timestamp"] = _normalize_timestamp(normalized["timestamp"])
    normalized = normalized.dropna(subset=REQUIRED_COLUMNS)
    normalized = normalized.sort_values("timestamp").drop_duplicates("timestamp")
    normalized = normalized.reset_index(drop=True)

    if len(normalized) < 25:
        raise ValueError("At least 25 candles are required for indicators and next-candle labels.")

    return normalized


def _normalize_timestamp(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce", utc=True)

    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().mean() > 0.8:
        median = numeric.dropna().median()
        if median > 10_000_000_000_000_000:
            unit = "ns"
        elif median > 10_000_000_000:
            unit = "ms"
        else:
            unit = "s"
        return pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True)
    return pd.to_datetime(series, errors="coerce", utc=True)


def classify_candles(df: pd.DataFrame, config: ClassificationConfig | None = None) -> pd.DataFrame:
    config = config or ClassificationConfig()
    out = normalize_ohlc_columns(df)

    out["body_size"] = (out["close"] - out["open"]).abs()
    out["upper_wick"] = out["high"] - out[["open", "close"]].max(axis=1)
    out["lower_wick"] = out[["open", "close"]].min(axis=1) - out["low"]
    out["total_range"] = (out["high"] - out["low"]).replace(0, np.nan)

    out["body_percentage"] = (out["body_size"] / out["total_range"]).fillna(0)
    out["upper_wick_percentage"] = (out["upper_wick"] / out["total_range"]).fillna(0)
    out["lower_wick_percentage"] = (out["lower_wick"] / out["total_range"]).fillna(0)
    out["candle_color"] = np.select(
        [out["close"] > out["open"], out["close"] < out["open"]],
        ["GREEN", "RED"],
        default="DOJI",
    )

    out["candle_type"] = _classify_types(out, config)
    out["trend_context"] = _trend_context(out, config.trend_window)
    out["support_resistance_zone"] = _support_resistance_zone(out, config.sr_window)
    out["previous_candle_color"] = out["candle_color"].shift(1).fillna("UNKNOWN")
    out["next_candle_color"] = out["candle_color"].shift(-1)

    ordered = [
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "candle_color",
        "body_size",
        "upper_wick",
        "lower_wick",
        "total_range",
        "body_percentage",
        "upper_wick_percentage",
        "lower_wick_percentage",
        "candle_type",
        "trend_context",
        "support_resistance_zone",
        "previous_candle_color",
        "next_candle_color",
    ]
    extra = [c for c in out.columns if c not in ordered]
    return out[ordered + extra]


def _classify_types(df: pd.DataFrame, config: ClassificationConfig) -> list[str]:
    types: list[str] = []
    for i, row in df.iterrows():
        body = float(row.body_size)
        total = float(row.total_range) if pd.notna(row.total_range) and row.total_range else 0.0
        upper = max(float(row.upper_wick), 0.0)
        lower = max(float(row.lower_wick), 0.0)
        body_pct = float(row.body_percentage)
        color = str(row.candle_color)

        candle_type = "Green Candle" if color == "GREEN" else "Red Candle" if color == "RED" else "Doji"
        if total == 0 or body_pct <= config.doji_body_pct:
            candle_type = "Doji"
        elif body_pct >= config.marubozu_body_pct and upper / total <= config.small_wick_pct and lower / total <= config.small_wick_pct:
            candle_type = "Marubozu"
        elif lower >= 2 * body and upper <= body and _body_near_top(row):
            candle_type = "Hammer"
        elif upper >= 2 * body and lower <= body and _body_near_bottom(row):
            candle_type = "Inverted Hammer"
        elif upper >= 2 * body and lower / total <= 0.20 and _recent_move(df, i) == "bullish":
            candle_type = "Shooting Star"
        elif body_pct <= 0.35 and upper > 0 and lower > 0:
            candle_type = "Spinning Top"
        elif lower >= 2 * body and upper <= body * 1.25:
            candle_type = "Pin Bar"

        if i > 0:
            prev = df.iloc[i - 1]
            current_low_body = min(row.open, row.close)
            current_high_body = max(row.open, row.close)
            prev_low_body = min(prev.open, prev.close)
            prev_high_body = max(prev.open, prev.close)
            covers_previous = current_low_body <= prev_low_body and current_high_body >= prev_high_body
            if prev.candle_color == "RED" and color == "GREEN" and covers_previous:
                candle_type = "Bullish Engulfing"
            elif prev.candle_color == "GREEN" and color == "RED" and covers_previous:
                candle_type = "Bearish Engulfing"
            elif row.high <= prev.high and row.low >= prev.low:
                candle_type = "Inside Bar"
            elif row.high >= prev.high and row.low <= prev.low:
                candle_type = "Outside Bar"

        types.append(candle_type)
    return types


def _body_near_top(row: pd.Series) -> bool:
    if row.total_range == 0:
        return False
    body_top = max(row.open, row.close)
    return (row.high - body_top) / row.total_range <= 0.25


def _body_near_bottom(row: pd.Series) -> bool:
    if row.total_range == 0:
        return False
    body_bottom = min(row.open, row.close)
    return (body_bottom - row.low) / row.total_range <= 0.25


def _recent_move(df: pd.DataFrame, index: int, lookback: int = 4) -> str:
    if index < lookback:
        return "unknown"
    start = df.iloc[index - lookback].close
    end = df.iloc[index - 1].close
    if end > start:
        return "bullish"
    if end < start:
        return "bearish"
    return "unknown"


def _trend_context(df: pd.DataFrame, window: int) -> list[str]:
    contexts: list[str] = []
    closes = df["close"].to_numpy()
    ranges = df["total_range"].replace(0, np.nan).bfill().ffill().fillna(0).to_numpy()
    for i in range(len(df)):
        if i < max(3, window - 1):
            contexts.append("Sideways")
            continue
        y = closes[i - window + 1 : i + 1]
        x = np.arange(len(y))
        slope = float(np.polyfit(x, y, 1)[0])
        avg_range = float(np.mean(ranges[i - window + 1 : i + 1])) or 1.0
        normalized_slope = slope / avg_range
        local_high = np.max(y[:-1])
        local_low = np.min(y[:-1])
        last = y[-1]

        if last > local_high:
            contexts.append("Breakout")
        elif last < local_low:
            contexts.append("Breakout")
        elif normalized_slope > 0.12:
            contexts.append("Uptrend")
        elif normalized_slope < -0.12:
            contexts.append("Downtrend")
        elif abs(normalized_slope) < 0.03:
            contexts.append("Sideways")
        elif (normalized_slope > 0 and last < y[-2]) or (normalized_slope < 0 and last > y[-2]):
            contexts.append("Pullback")
        else:
            contexts.append("Reversal area")
    return contexts


def _support_resistance_zone(df: pd.DataFrame, window: int) -> list[str]:
    zones: list[str] = []
    for i, row in df.iterrows():
        start = max(0, i - window + 1)
        segment = df.iloc[start : i + 1]
        support = float(segment["low"].min())
        resistance = float(segment["high"].max())
        price = float(row.close)
        total = max(resistance - support, 1e-12)
        support_dist = abs(price - support) / total
        resistance_dist = abs(resistance - price) / total

        if resistance_dist <= 0.12:
            zones.append("Near resistance")
        elif support_dist <= 0.12:
            zones.append("Near support")
        elif total <= float(segment["total_range"].mean() or 0) * 2:
            zones.append("Unclear zone")
        else:
            zones.append("Middle range")
    return zones


def candles_to_records(df: pd.DataFrame, limit: int = 200) -> list[dict]:
    records = df.tail(limit).copy()
    records["timestamp"] = records["timestamp"].astype(str)
    numeric_cols: Iterable[str] = records.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        records[col] = records[col].replace([np.inf, -np.inf], np.nan).round(6)
    return records.where(pd.notna(records), None).to_dict(orient="records")
