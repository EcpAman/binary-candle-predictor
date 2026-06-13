from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class DetectedCandle:
    x: int
    open: float
    high: float
    low: float
    close: float
    color: str
    body_height: int
    wick_height: int


def detect_candles_from_image(image_bytes: bytes, max_candles: int = 20) -> tuple[pd.DataFrame, list[dict[str, Any]], str]:
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError("OpenCV is required for screenshot mode. Install opencv-python.") from exc

    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode uploaded image.")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    green_mask = cv2.inRange(hsv, np.array([35, 35, 35]), np.array([95, 255, 255]))
    red_mask_1 = cv2.inRange(hsv, np.array([0, 45, 35]), np.array([12, 255, 255]))
    red_mask_2 = cv2.inRange(hsv, np.array([165, 45, 35]), np.array([179, 255, 255]))
    red_mask = cv2.bitwise_or(red_mask_1, red_mask_2)

    kernel = np.ones((3, 3), np.uint8)
    green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

    candidates = _body_candidates(cv2, green_mask, "GREEN") + _body_candidates(cv2, red_mask, "RED")
    candidates = _merge_close_bodies(candidates)
    if not candidates:
        raise ValueError("No red or green candle bodies were detected. Try a clearer chart screenshot.")

    candles = []
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height = image.shape[0]
    for candidate in candidates:
        x, y, w, h, color = candidate
        cx = x + w // 2
        scan_left = max(cx - max(2, w // 4), 0)
        scan_right = min(cx + max(2, w // 4), gray.shape[1] - 1)
        column = gray[:, scan_left:scan_right]
        dark_or_colored = column < 210
        ys = np.where(dark_or_colored.any(axis=1))[0]
        wick_top = int(ys.min()) if len(ys) else y
        wick_bottom = int(ys.max()) if len(ys) else y + h

        top_price = _price_from_y(wick_top, height)
        bottom_price = _price_from_y(wick_bottom, height)
        body_top_price = _price_from_y(y, height)
        body_bottom_price = _price_from_y(y + h, height)
        if color == "GREEN":
            open_price = body_bottom_price
            close_price = body_top_price
        else:
            open_price = body_top_price
            close_price = body_bottom_price

        candles.append(
            DetectedCandle(
                x=cx,
                open=open_price,
                high=top_price,
                low=bottom_price,
                close=close_price,
                color=color,
                body_height=h,
                wick_height=max(0, wick_bottom - wick_top),
            )
        )

    candles = sorted(candles, key=lambda c: c.x)[-max_candles:]
    df = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp.utcnow() - pd.Timedelta(minutes=len(candles) - i),
                "open": c.open,
                "high": c.high,
                "low": c.low,
                "close": c.close,
                "volume": 0,
            }
            for i, c in enumerate(candles)
        ]
    )
    raw = [c.__dict__ for c in candles]
    warning = "Screenshot mode estimates candle geometry from pixels and is less reliable than OHLC CSV data."
    return df, raw, warning


def _body_candidates(cv2: Any, mask: np.ndarray, color: str) -> list[tuple[int, int, int, int, str]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = []
    image_area = mask.shape[0] * mask.shape[1]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < max(20, image_area * 0.00002):
            continue
        if h < 4 or w < 2:
            continue
        if h / max(w, 1) > 20:
            continue
        output.append((x, y, w, h, color))
    return output


def _merge_close_bodies(candidates: list[tuple[int, int, int, int, str]]) -> list[tuple[int, int, int, int, str]]:
    candidates = sorted(candidates, key=lambda item: item[0] + item[2] / 2)
    merged: list[tuple[int, int, int, int, str]] = []
    for item in candidates:
        x, y, w, h, color = item
        cx = x + w / 2
        if merged:
            px, py, pw, ph, pcolor = merged[-1]
            pcx = px + pw / 2
            if abs(cx - pcx) <= max(w, pw) * 0.6 and color == pcolor:
                nx = min(px, x)
                ny = min(py, y)
                nr = max(px + pw, x + w)
                nb = max(py + ph, y + h)
                merged[-1] = (nx, ny, nr - nx, nb - ny, color)
                continue
        merged.append(item)
    return merged


def _price_from_y(y: int, height: int) -> float:
    return round((height - y) / max(height, 1), 6)
