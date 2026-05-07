from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data_loader import prepare_dataset
from src.model_selector import compare_models
from src.models.arima_model import ARIMAModel
from src.models.lstm_model import LSTMModel
from src.models.prophet_model import ProphetModel
from src.models.xgboost_model import XGBoostModel


@dataclass
class ForecastOutput:
    selected_model: str
    forecast: list[float]


class Forecaster:
    """Coordinates loading data, selecting model, and forecasting."""

    def __init__(self, data_path: str | Path) -> None:
        self.data_path = Path(data_path)

    def _create_model(self, name: str):
        registry = {
            "arima": ARIMAModel,
            "prophet": ProphetModel,
            "xgboost": XGBoostModel,
            "lstm": LSTMModel,
        }
        if name not in registry:
            raise ValueError(f"Unsupported model name: {name}")
        return registry[name]()

    def run(self, horizon: int = 7, preferred_model: str | None = None) -> ForecastOutput:
        df = prepare_dataset(self.data_path)

        model_name = preferred_model
        if model_name is None:
            best_name, _ = compare_models(df, horizon=horizon)
            model_name = best_name

        model = self._create_model(model_name)
        model.fit(df)

        if model_name == "prophet":
            preds = model.predict(df, horizon)
        else:
            preds = model.predict(horizon)

        return ForecastOutput(
            selected_model=model_name,
            forecast=[float(v) for v in preds],
        )


def forecast_to_frame(df: pd.DataFrame, values: list[float]) -> pd.DataFrame:
    """Create a dated forecast frame from latest ds in input data."""
    start = df["ds"].max() + pd.Timedelta(days=1)
    dates = pd.date_range(start=start, periods=len(values), freq="D")
    return pd.DataFrame({"ds": dates, "yhat": values})
