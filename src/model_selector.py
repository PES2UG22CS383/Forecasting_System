from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.arima_model import ARIMAModel
from src.models.lstm_model import LSTMModel
from src.models.prophet_model import ProphetModel
from src.models.xgboost_model import XGBoostModel


@dataclass
class ModelResult:
    name: str
    rmse: float
    mape: float
    predictions: np.ndarray


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    safe_true = np.where(y_true == 0, 1e-8, y_true)
    return float(np.mean(np.abs((y_true - y_pred) / safe_true)) * 100)


def compare_models(df: pd.DataFrame, horizon: int = 7) -> tuple[str, list[ModelResult]]:
    """Train and evaluate multiple models; return best model name and all scores."""
    if len(df) <= horizon + 20:
        raise ValueError("Need more historical rows to evaluate models reliably.")

    train = df.iloc[:-horizon].copy()
    test = df.iloc[-horizon:].copy()
    y_true = test["y"].to_numpy(dtype=float)

    candidates: dict[str, object] = {
        "arima": ARIMAModel(),
        "xgboost": XGBoostModel(),
    }

    try:
        candidates["prophet"] = ProphetModel()
    except Exception:
        pass

    try:
        candidates["lstm"] = LSTMModel()
    except Exception:
        pass

    results: list[ModelResult] = []

    for name, model in candidates.items():
        try:
            model.fit(train)
            if name == "prophet":
                preds = model.predict(train, horizon)
            else:
                preds = model.predict(horizon)

            result = ModelResult(
                name=name,
                rmse=_rmse(y_true, preds),
                mape=_mape(y_true, preds),
                predictions=preds,
            )
            results.append(result)
        except Exception:
            continue

    if not results:
        raise RuntimeError("No model could be trained successfully.")

    best = min(results, key=lambda r: r.rmse)
    return best.name, results
