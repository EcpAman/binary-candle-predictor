from __future__ import annotations

import numpy as np
import pandas as pd

from candle_classifier import classify_candles


NUMERIC_FEATURES = [
    "green_count",
    "red_count",
    "green_red_ratio",
    "avg_body_size",
    "avg_wick_size",
    "consecutive_green",
    "consecutive_red",
    "momentum_score",
    "volatility_score",
    "support_resistance_distance",
    "trend_slope",
    "ema_5",
    "ema_9",
    "ema_20",
    "rsi_14",
    "atr",
    "bollinger_position",
    "close_position_in_range",
    "breakout_candle",
    "rejection_wick",
    "last_body_percentage",
    "last_upper_wick_percentage",
    "last_lower_wick_percentage",
]

CATEGORICAL_FEATURES = [
    "last_candle_type",
    "last_3_candle_pattern",
    "last_5_candle_direction",
    "trend_context",
    "support_resistance_zone",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def enrich_candles(df: pd.DataFrame) -> pd.DataFrame:
    enriched = classify_candles(df)
    close = enriched["close"]
    high = enriched["high"]
    low = enriched["low"]

    enriched["ema_5"] = close.ewm(span=5, adjust=False).mean()
    enriched["ema_9"] = close.ewm(span=9, adjust=False).mean()
    enriched["ema_20"] = close.ewm(span=20, adjust=False).mean()
    enriched["rsi_14"] = _rsi(close, 14)
    enriched["atr"] = _atr(enriched, 14)
    rolling_mean = close.rolling(20, min_periods=5).mean()
    rolling_std = close.rolling(20, min_periods=5).std().replace(0, np.nan)
    upper_band = rolling_mean + 2 * rolling_std
    lower_band = rolling_mean - 2 * rolling_std
    enriched["bollinger_position"] = ((close - lower_band) / (upper_band - lower_band)).clip(0, 1).fillna(0.5)
    enriched["close_position_in_range"] = ((close - low) / (high - low).replace(0, np.nan)).fillna(0.5)
    enriched["breakout_candle"] = (
        (close > high.shift(1).rolling(10, min_periods=3).max())
        | (close < low.shift(1).rolling(10, min_periods=3).min())
    ).astype(int)
    wick_max = enriched[["upper_wick", "lower_wick"]].max(axis=1)
    enriched["rejection_wick"] = (wick_max >= 1.8 * enriched["body_size"].replace(0, np.nan)).fillna(False).astype(int)
    enriched["range_zscore"] = _rolling_zscore(enriched["total_range"], 30)
    return enriched.replace([np.inf, -np.inf], np.nan)


def build_supervised_dataset(df: pd.DataFrame, window_size: int = 20) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    candles = enrich_candles(df)
    rows: list[dict] = []
    labels: list[str] = []
    contexts: list[dict] = []

    for end_idx in range(window_size - 1, len(candles) - 1):
        window = candles.iloc[end_idx - window_size + 1 : end_idx + 1]
        last = window.iloc[-1]
        label = candles.iloc[end_idx + 1]["candle_color"]
        if label not in {"GREEN", "RED"}:
            continue

        features = _window_features(window)
        rows.append(features)
        labels.append(label)
        contexts.append(
            {
                "timestamp": str(last["timestamp"]),
                "actual_next": label,
                "trend_context": last["trend_context"],
                "candle_type": last["candle_type"],
                "volatility_score": features["volatility_score"],
                "total_range": float(last["total_range"] or 0),
                "range_zscore": float(last.get("range_zscore", 0) or 0),
            }
        )

    if not rows:
        raise ValueError("No supervised rows could be created. Check that next candles are GREEN or RED.")

    X = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    y = pd.Series(labels, name="next_candle_color")
    context = pd.DataFrame(contexts)
    return X, y, context


def latest_feature_row(df: pd.DataFrame, window_size: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    candles = enrich_candles(df)
    if len(candles) < window_size:
        raise ValueError(f"At least {window_size} candles are required for prediction.")
    window = candles.tail(window_size)
    return pd.DataFrame([_window_features(window)], columns=FEATURE_COLUMNS), candles


def _window_features(window: pd.DataFrame) -> dict:
    colors = window["candle_color"].tolist()
    green_count = colors.count("GREEN")
    red_count = colors.count("RED")
    last = window.iloc[-1]
    last_3 = "".join("G" if c == "GREEN" else "R" if c == "RED" else "D" for c in colors[-3:])
    last_5_colors = colors[-5:]
    last_5_direction = "GREEN_DOMINANT" if last_5_colors.count("GREEN") > last_5_colors.count("RED") else "RED_DOMINANT"
    if last_5_colors.count("GREEN") == last_5_colors.count("RED"):
        last_5_direction = "MIXED"

    close = window["close"].to_numpy(dtype=float)
    x = np.arange(len(close))
    slope = float(np.polyfit(x, close, 1)[0]) if len(close) > 1 else 0.0
    avg_range = float(window["total_range"].replace(0, np.nan).mean() or 1.0)
    trend_slope = slope / max(avg_range, 1e-12)
    momentum = (float(close[-1]) - float(close[0])) / max(avg_range, 1e-12)
    volatility = float(window["total_range"].std() / max(avg_range, 1e-12)) if len(window) > 1 else 0.0

    support = float(window["low"].min())
    resistance = float(window["high"].max())
    sr_range = max(resistance - support, 1e-12)
    sr_distance = min(abs(float(last["close"]) - support), abs(resistance - float(last["close"]))) / sr_range

    return {
        "green_count": green_count,
        "red_count": red_count,
        "green_red_ratio": green_count / max(red_count, 1),
        "avg_body_size": float(window["body_size"].mean()),
        "avg_wick_size": float((window["upper_wick"] + window["lower_wick"]).mean()),
        "consecutive_green": _consecutive(colors, "GREEN"),
        "consecutive_red": _consecutive(colors, "RED"),
        "last_candle_type": str(last["candle_type"]),
        "last_3_candle_pattern": last_3,
        "last_5_candle_direction": last_5_direction,
        "momentum_score": momentum,
        "volatility_score": volatility,
        "support_resistance_distance": sr_distance,
        "trend_slope": trend_slope,
        "ema_5": float(last["ema_5"]),
        "ema_9": float(last["ema_9"]),
        "ema_20": float(last["ema_20"]),
        "rsi_14": float(last["rsi_14"]) if pd.notna(last["rsi_14"]) else 50.0,
        "atr": float(last["atr"]) if pd.notna(last["atr"]) else avg_range,
        "bollinger_position": float(last["bollinger_position"]),
        "close_position_in_range": float(last["close_position_in_range"]),
        "breakout_candle": int(last["breakout_candle"]),
        "rejection_wick": int(last["rejection_wick"]),
        "last_body_percentage": float(last["body_percentage"]),
        "last_upper_wick_percentage": float(last["upper_wick_percentage"]),
        "last_lower_wick_percentage": float(last["lower_wick_percentage"]),
        "trend_context": str(last["trend_context"]),
        "support_resistance_zone": str(last["support_resistance_zone"]),
    }


def _rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).rolling(period, min_periods=period).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - (100 / (1 + rs))).fillna(50)


def _atr(df: pd.DataFrame, period: int) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean().fillna(tr.expanding().mean())


def _rolling_zscore(series: pd.Series, period: int) -> pd.Series:
    mean = series.rolling(period, min_periods=5).mean()
    std = series.rolling(period, min_periods=5).std().replace(0, np.nan)
    return ((series - mean) / std).fillna(0)


def _consecutive(colors: list[str], target: str) -> int:
    count = 0
    for color in reversed(colors):
        if color == target:
            count += 1
        else:
            break
    return count
