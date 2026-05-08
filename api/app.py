import pandas as pd
import numpy as np
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Optional, List
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import joblib
import sys
import os

# ── Pydantic Models ───────────────────────────────────────────────────────────

class ForecastPoint(BaseModel):
    date:     str
    forecast: int
    model:    str

class ForecastResponse(BaseModel):
    state:        str
    steps:        int
    best_model:   str
    forecasts:    List[ForecastPoint]
    generated_at: str

class StateInfoResponse(BaseModel):
    state:          str
    best_model:     str
    arima_rmse:     float
    prophet_rmse:   float
    xgboost_rmse:   float
    lstm_rmse:      float
    best_rmse:      float

class HealthResponse(BaseModel):
    status:       str
    states_loaded: int
    models_loaded: List[str]
    data_range:   str
    generated_at: str


# ── App Lifespan (startup/shutdown) ──────────────────────────────────────────

PIPELINE_CONTEXT = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pipeline on startup — once, shared across all requests."""
    print("[API] Starting up — loading pipeline...")
    try:
        from src.forecaster import run_full_pipeline
        context = run_full_pipeline(retrain=False)
        PIPELINE_CONTEXT["ctx"] = context
        print("[API] ✅ Pipeline loaded successfully")
    except Exception as e:
        print(f"[API] ❌ Pipeline failed to load: {e}")
        raise
    yield
    print("[API] Shutting down...")


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "Sales Forecasting API",
    description = "Beverage sales forecasting for 42 US states using ARIMA, Prophet, XGBoost & LSTM",
    version     = "1.0.0",
    lifespan    = lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Helper ────────────────────────────────────────────────────────────────────

def get_context():
    if "ctx" not in PIPELINE_CONTEXT:
        raise HTTPException(status_code=503, detail="Pipeline not loaded yet")
    return PIPELINE_CONTEXT["ctx"]


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
def root():
    return {
        "message": "Sales Forecasting API",
        "docs":    "/docs",
        "health":  "/health",
        "endpoints": [
            "GET /health",
            "GET /states",
            "GET /forecast/{state}",
            "GET /forecast/all",
            "GET /leaderboard",
            "GET /models/{state}"
        ]
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    ctx = get_context()
    df  = ctx["df"]
    return HealthResponse(
        status        = "ok",
        states_loaded = df["state"].nunique(),
        models_loaded = ["arima", "prophet", "xgboost", "lstm"],
        data_range    = f"{df['date'].min().date()} → {df['date'].max().date()}",
        generated_at  = datetime.now().isoformat()
    )


@app.get("/states", tags=["States"])
def list_states():
    """List all available states."""
    ctx    = get_context()
    states = sorted(ctx["df"]["state"].unique().tolist())
    return {
        "total":  len(states),
        "states": states
    }


@app.get("/forecast/{state}", response_model=ForecastResponse, tags=["Forecast"])
def forecast_state(
    state: str,
    steps: int = Query(default=8, ge=1, le=52, description="Number of periods to forecast"),
    model: Optional[str] = Query(default=None, description="Override model: arima|prophet|xgboost|lstm")
):
    """
    Forecast sales for a specific state.
    
    - **state**: US state name (e.g. Texas, California)
    - **steps**: Number of future periods (default 8, max 52)
    - **model**: Optional model override
    """
    ctx = get_context()

    # Normalise state name
    state = state.strip().title()

    available = ctx["df"]["state"].unique().tolist()
    if state not in available:
        raise HTTPException(
            status_code = 404,
            detail      = f"State '{state}' not found. Available: {sorted(available)}"
        )

    # Validate model override
    valid_models = ["arima", "prophet", "xgboost", "lstm"]
    if model and model.lower() not in valid_models:
        raise HTTPException(
            status_code = 400,
            detail      = f"Invalid model '{model}'. Choose from: {valid_models}"
        )

    try:
        from src.forecaster import forecast_state as _forecast
        fc = _forecast(
            state          = state,
            steps          = steps,
            context        = ctx,
            model_override = model.lower() if model else None
        )

        best_model = fc["model"].iloc[0] if len(fc) > 0 else "unknown"

        forecasts = [
            ForecastPoint(
                date     = row["date"].strftime("%Y-%m-%d"),
                forecast = int(row["forecast"]),
                model    = row["model"]
            )
            for _, row in fc.iterrows()
        ]

        return ForecastResponse(
            state        = state,
            steps        = steps,
            best_model   = best_model,
            forecasts    = forecasts,
            generated_at = datetime.now().isoformat()
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast failed: {str(e)}")


@app.get("/forecast", tags=["Forecast"])
def forecast_all(
    steps: int = Query(default=8, ge=1, le=52, description="Periods to forecast")
):
    """Forecast all 42 states at once."""
    ctx = get_context()

    try:
        from src.forecaster import forecast_all_states
        all_fc = forecast_all_states(steps=steps, context=ctx)

        # Group by state
        result = {}
        for state, group in all_fc.groupby("state"):
            result[state] = {
                "model": group["model"].iloc[0],
                "forecasts": [
                    {
                        "date":     row["date"].strftime("%Y-%m-%d"),
                        "forecast": int(row["forecast"])
                    }
                    for _, row in group.iterrows()
                ]
            }

        return {
            "steps":        steps,
            "states_count": len(result),
            "generated_at": datetime.now().isoformat(),
            "data":         result
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast failed: {str(e)}")


@app.get("/leaderboard", tags=["Models"])
def leaderboard():
    """Model comparison leaderboard — RMSE per state for all 4 models."""
    ctx    = get_context()
    lb     = ctx["leaderboard"]

    win_counts = lb["best_model"].value_counts().to_dict()

    return {
        "summary": {
            "winner_overall": lb["best_model"].value_counts().index[0],
            "win_counts":     win_counts
        },
        "leaderboard": lb.replace({np.inf: None}).to_dict(orient="records"),
        "generated_at": datetime.now().isoformat()
    }


@app.get("/models/{state}", response_model=StateInfoResponse, tags=["Models"])
def model_info(state: str):
    """Get model comparison details for a specific state."""
    ctx   = get_context()
    state = state.strip().title()
    lb    = ctx["leaderboard"]

    row = lb[lb["state"] == state]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"State '{state}' not found")

    row = row.iloc[0]
    return StateInfoResponse(
        state        = state,
        best_model   = row["best_model"],
        arima_rmse   = float(row["arima_rmse"])   if row["arima_rmse"]   != np.inf else -1,
        prophet_rmse = float(row["prophet_rmse"]) if row["prophet_rmse"] != np.inf else -1,
        xgboost_rmse = float(row["xgboost_rmse"]) if row["xgboost_rmse"] != np.inf else -1,
        lstm_rmse    = float(row["lstm_rmse"])    if row["lstm_rmse"]    != np.inf else -1,
        best_rmse    = float(row["best_rmse"])    if row["best_rmse"]    != np.inf else -1
    )