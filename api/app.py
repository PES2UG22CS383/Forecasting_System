from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.forecaster import Forecaster


app = FastAPI(title="Forecasting API", version="1.0.0")


class ForecastRequest(BaseModel):
    file_path: str = Field(default="data/sales_data.xlsx")
    horizon: int = Field(default=7, ge=1, le=365)
    model: str | None = Field(default=None, description="Optional: arima, prophet, xgboost, lstm")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/forecast")
def forecast(req: ForecastRequest):
    try:
        forecaster = Forecaster(Path(req.file_path))
        result = forecaster.run(horizon=req.horizon, preferred_model=req.model)
        return {
            "selected_model": result.selected_model,
            "horizon": req.horizon,
            "forecast": result.forecast,
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
