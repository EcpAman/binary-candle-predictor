from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse

from backtest import run_backtest
from candle_classifier import candles_to_records, classify_candles
from feature_engineering import latest_feature_row
from image_candle_detector import detect_candles_from_image
from train_model import MODEL_PATH, load_model, predict_with_model, train_models


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
WARNING = "This is not financial advice. Use only for study and paper trading. Predictions are probabilistic and not guaranteed."

app = FastAPI(title="Trading Candle Predictor", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_exists": MODEL_PATH.exists(), "warning": WARNING}


@app.get("/sample-csv", response_class=PlainTextResponse)
def sample_csv() -> str:
    return "\n".join(
        [
            "timestamp,open,high,low,close,volume",
            "2026-06-13 09:00:00,1.08210,1.08280,1.08190,1.08255,42",
            "2026-06-13 09:01:00,1.08255,1.08270,1.08200,1.08218,37",
            "2026-06-13 09:02:00,1.08218,1.08295,1.08210,1.08290,51",
        ]
    )


@app.get("/data-files")
def data_files() -> dict[str, Any]:
    files = []
    for path in DATA_DIR.rglob("*.csv"):
        files.append({"name": path.name, "path": str(path.relative_to(BASE_DIR)), "size_bytes": path.stat().st_size})
    return {
        "files": files[:500],
        "count": len(files),
        "data_repo": "backend/data/quotex-historical-data",
        "note": "Run the cloned repo's download_data.py to export Quotex OHLC CSVs, then upload one here.",
    }


@app.post("/analyze-csv")
async def analyze_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    df = await _read_csv(file)
    candles = classify_candles(df)
    prediction = _optional_prediction(candles)
    return {
        "rows": len(candles),
        "candles": candles_to_records(candles),
        "prediction": prediction,
        "warning": WARNING,
    }


@app.post("/train")
async def train(file: UploadFile = File(...), window_size: int = Form(20)) -> dict[str, Any]:
    df = await _read_csv(file)
    try:
        report = train_models(df, window_size=window_size)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return report


@app.post("/predict-csv")
async def predict_csv(file: UploadFile = File(...), confidence_threshold: float = Form(0.65)) -> dict[str, Any]:
    df = await _read_csv(file)
    try:
        bundle = load_model()
        X_latest, candles = latest_feature_row(df, window_size=int(bundle.get("window_size", 20)))
        result = predict_with_model(bundle, X_latest, threshold=confidence_threshold)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "prediction": result.prediction,
        "confidence": round(result.confidence, 4),
        "probabilities": result.probabilities,
        "reason": result.reason,
        "filters": result.filters,
        "candles": candles_to_records(candles),
        "warning": WARNING,
    }


@app.post("/backtest")
async def backtest(file: UploadFile = File(...), confidence_threshold: float = Form(0.65)) -> dict[str, Any]:
    df = await _read_csv(file)
    try:
        bundle = load_model()
        return run_backtest(df, bundle, confidence_threshold=confidence_threshold)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/detect-image")
async def detect_image(file: UploadFile = File(...), confidence_threshold: float = Form(0.65)) -> dict[str, Any]:
    image_bytes = await file.read()
    try:
        df, raw_detections, image_warning = detect_candles_from_image(image_bytes)
        candles = classify_candles(df)
        prediction = _optional_prediction(candles, confidence_threshold, source="image")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "detected_count": len(candles),
        "raw_detections": raw_detections,
        "candles": candles_to_records(candles),
        "prediction": prediction,
        "warning": f"{WARNING} {image_warning}",
    }


async def _read_csv(file: UploadFile) -> pd.DataFrame:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")
    try:
        return pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read CSV: {exc}") from exc


def _optional_prediction(candles: pd.DataFrame, confidence_threshold: float = 0.65, source: str = "csv") -> dict[str, Any]:
    if not MODEL_PATH.exists():
        return {
            "prediction": "NO TRADE",
            "confidence": 0,
            "reason": "No trained model is available yet. Train with historical OHLC CSV data first.",
            "filters": ["model_not_trained"],
        }
    try:
        bundle = load_model()
        X_latest, _ = latest_feature_row(candles, window_size=int(bundle.get("window_size", 20)))
        result = predict_with_model(bundle, X_latest, threshold=confidence_threshold, context={"source": source})
        return {
            "prediction": result.prediction,
            "confidence": round(result.confidence, 4),
            "probabilities": result.probabilities,
            "reason": result.reason,
            "filters": result.filters,
        }
    except Exception as exc:
        return {
            "prediction": "NO TRADE",
            "confidence": 0,
            "reason": f"Prediction skipped: {exc}",
            "filters": ["prediction_error"],
        }
