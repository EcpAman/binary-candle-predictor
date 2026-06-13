from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from feature_engineering import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, build_supervised_dataset


MODEL_PATH = Path(__file__).resolve().parent / "models" / "candle_model.joblib"


@dataclass
class PredictionResult:
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    reason: str
    filters: list[str]


def train_models(df: pd.DataFrame, window_size: int = 20) -> dict[str, Any]:
    X, y, context = build_supervised_dataset(df, window_size=window_size)
    if len(X) < 80:
        raise ValueError("Training requires at least 100 raw candles, preferably thousands for useful results.")

    split = max(int(len(X) * 0.8), 1)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    context_test = context.iloc[split:].reset_index(drop=True)
    if len(X_test) < 10:
        raise ValueError("Not enough newer candles for a reliable time-ordered test split.")

    candidates = _candidate_models()
    reports: list[dict[str, Any]] = []
    best_name = ""
    best_score = -1.0
    best_pipeline: Pipeline | None = None

    for name, estimator in candidates.items():
        pipeline = Pipeline([("preprocess", _preprocessor()), ("model", estimator)])
        try:
            fold_scores = walk_forward_scores(pipeline, X_train, y_train)
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            report = _metric_report(name, y_test, y_pred)
            report["walk_forward_accuracy"] = round(float(np.mean(fold_scores)), 4) if fold_scores else None
        except Exception as exc:
            reports.append({"model_name": name, "error": str(exc)})
            continue
        reports.append(report)

        score = report["f1_macro"]
        if score > best_score:
            best_name = name
            best_score = score
            best_pipeline = pipeline

    if best_pipeline is None:
        raise RuntimeError("Model training failed.")

    test_probabilities = _predict_probability_rows(best_pipeline, X_test)
    best_predictions = best_pipeline.predict(X_test)
    evaluation = _metric_report(best_name, y_test, best_predictions)
    evaluation["classification_report"] = classification_report(y_test, best_predictions, output_dict=True, zero_division=0)
    evaluation["confusion_matrix"] = _confusion_payload(y_test, best_predictions)
    evaluation["test_rows"] = len(X_test)

    bundle = {
        "model": best_pipeline,
        "model_name": best_name,
        "window_size": window_size,
        "feature_columns": FEATURE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "trained_rows": len(X_train),
        "tested_rows": len(X_test),
        "reports": reports,
        "evaluation": evaluation,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    return {
        "model_name": best_name,
        "model_path": str(MODEL_PATH),
        "trained_rows": len(X_train),
        "tested_rows": len(X_test),
        "model_reports": reports,
        "evaluation": evaluation,
        "preview_predictions": _preview_predictions(context_test, y_test, best_predictions, test_probabilities),
        "warning": _risk_warning(),
    }


def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError("No trained model found. Train a model with a CSV first.")
    return joblib.load(path)


def predict_with_model(bundle: dict[str, Any], X: pd.DataFrame, threshold: float = 0.65, context: dict[str, Any] | None = None) -> PredictionResult:
    model: Pipeline = bundle["model"]
    probabilities = _predict_probabilities(model, X)
    if not probabilities:
        return PredictionResult("NO TRADE", 0.0, {}, "Model could not estimate class probabilities.", ["probability_unavailable"])

    best_label = max(probabilities, key=probabilities.get)
    confidence = float(probabilities[best_label])
    filters = _risk_filters(X.iloc[0], confidence, threshold)
    prediction = best_label if not filters else "NO TRADE"
    reason = _prediction_reason(X.iloc[0], best_label, confidence, filters, context)
    return PredictionResult(prediction, confidence, probabilities, reason, filters)


def walk_forward_scores(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, folds: int = 4) -> list[float]:
    if len(X) < 80:
        return []
    scores: list[float] = []
    fold_size = max(len(X) // (folds + 1), 20)
    for fold in range(1, folds + 1):
        train_end = fold_size * fold
        test_end = min(train_end + fold_size, len(X))
        if test_end <= train_end or train_end < 40:
            continue
        fold_pipeline = Pipeline([("preprocess", _preprocessor()), ("model", clone(pipeline.named_steps["model"]))])
        fold_pipeline.fit(X.iloc[:train_end], y.iloc[:train_end])
        pred = fold_pipeline.predict(X.iloc[train_end:test_end])
        scores.append(float(accuracy_score(y.iloc[train_end:test_end], pred)))
    return scores


def _candidate_models() -> dict[str, Any]:
    models: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        ),
    }
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
        )
    except Exception:
        pass
    return models


def _preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def _metric_report(name: str, y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    return {
        "model_name": name,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def _predict_probabilities(model: Pipeline, X: pd.DataFrame) -> dict[str, float]:
    if not hasattr(model, "predict_proba"):
        return {}
    proba = model.predict_proba(X)[0]
    classes = model.classes_
    return {str(cls): round(float(prob), 4) for cls, prob in zip(classes, proba)}


def _predict_probability_rows(model: Pipeline, X: pd.DataFrame) -> list[dict[str, float]]:
    if not hasattr(model, "predict_proba"):
        return []
    matrix = model.predict_proba(X)
    classes = model.classes_
    return [{str(cls): round(float(prob), 4) for cls, prob in zip(classes, row)} for row in matrix]


def _confusion_payload(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    labels = ["GREEN", "RED"]
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {"labels": labels, "matrix": matrix.tolist()}


def _preview_predictions(context: pd.DataFrame, y_true: pd.Series, y_pred: np.ndarray, probabilities: list[dict[str, float]]) -> list[dict[str, Any]]:
    rows = []
    for i in range(min(15, len(y_pred))):
        pred = str(y_pred[i])
        rows.append(
            {
                "timestamp": context.iloc[i]["timestamp"],
                "actual": str(y_true.iloc[i]),
                "prediction": pred,
                "confidence": probabilities[i].get(pred, None) if i < len(probabilities) else None,
                "trend_context": context.iloc[i]["trend_context"],
                "candle_type": context.iloc[i]["candle_type"],
            }
        )
    return rows


def _risk_filters(row: pd.Series, confidence: float, threshold: float) -> list[str]:
    filters: list[str] = []
    if confidence < threshold:
        filters.append("confidence_below_threshold")
    if row.get("trend_context") == "Sideways":
        filters.append("sideways_market")
    if row.get("support_resistance_zone") == "Unclear zone":
        filters.append("unclear_zone")
    if float(row.get("volatility_score", 0) or 0) < 0.08:
        filters.append("range_too_small")
    if float(row.get("volatility_score", 0) or 0) > 1.6:
        filters.append("large_spike_or_high_volatility")
    return filters


def _prediction_reason(row: pd.Series, raw_label: str, confidence: float, filters: list[str], context: dict[str, Any] | None) -> str:
    pieces = [
        f"raw model direction favors {raw_label}",
        f"confidence is {confidence:.1%}",
        f"trend context is {row.get('trend_context')}",
        f"last candle type is {row.get('last_candle_type')}",
        f"momentum score is {float(row.get('momentum_score', 0)):.3f}",
        f"volatility score is {float(row.get('volatility_score', 0)):.3f}",
    ]
    if context and context.get("source") == "image":
        pieces.append("screenshot mode uses approximate candle geometry and is less reliable than OHLC data")
    if filters:
        pieces.append("risk filters returned NO TRADE: " + ", ".join(filters))
    return "; ".join(pieces) + "."


def _risk_warning() -> str:
    return "This is not financial advice. Predictions are probabilistic, not guaranteed, and should be used only for study and paper trading."
