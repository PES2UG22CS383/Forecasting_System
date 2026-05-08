import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from src.data_loader import load_and_clean
from src.feature_engineering import engineer_features, train_val_split
from src.model_selector import load_all_results, build_leaderboard, select_and_forecast

MODEL_DIR = Path("models")


def run_full_pipeline(retrain: bool = False) -> dict:
    """
    End-to-end pipeline:
    1. Load & clean data
    2. Engineer features
    3. Train/val split
    4. Load or retrain all models
    5. Build leaderboard
    6. Return ready-to-use forecaster context
    """
    print("=" * 60)
    print("  FORECASTING PIPELINE")
    print("=" * 60)

    # Step 1-3: Data
    df         = load_and_clean()
    df         = engineer_features(df)
    train, val = train_val_split(df)

    # Step 4: Train models if needed
    if retrain:
        print("\n[PIPELINE] Retraining all models...")
        _retrain_all(train, val)

    # Step 5: Load results & build leaderboard
    all_results = load_all_results()
    leaderboard = build_leaderboard(all_results)

    context = {
        "df":          df,
        "train":       train,
        "val":         val,
        "all_results": all_results,
        "leaderboard": leaderboard
    }

    # Save context metadata
    joblib.dump(leaderboard, MODEL_DIR / "leaderboard.pkl")

    print("\n[PIPELINE] ✅ Pipeline ready!")
    print(f"[PIPELINE] States available : {sorted(df['state'].unique())}")
    print(f"[PIPELINE] Date range       : {df['date'].min().date()} → {df['date'].max().date()}")

    return context


def _retrain_all(train: pd.DataFrame, val: pd.DataFrame):
    """Retrain all 4 models from scratch."""
    from src.models.arima_model   import train_all_states_arima
    from src.models.prophet_model import train_all_states_prophet
    from src.models.xgboost_model import train_xgboost_global
    from src.models.lstm_model    import train_lstm_global

    print("[PIPELINE] Training ARIMA...")
    train_all_states_arima(train, val)

    print("[PIPELINE] Training Prophet...")
    train_all_states_prophet(train, val)

    print("[PIPELINE] Training XGBoost...")
    train_xgboost_global(train, val)

    print("[PIPELINE] Training LSTM...")
    train_lstm_global(train, val)


def forecast_state(
    state:   str,
    steps:   int     = 8,
    context: dict    = None,
    model_override: str = None
) -> pd.DataFrame:
    """
    Forecast next `steps` periods for a given state.
    Optionally override model selection with model_override.
    """
    if context is None:
        raise ValueError("Pass pipeline context from run_full_pipeline()")

    df          = context["df"]
    all_results = context["all_results"]
    leaderboard = context["leaderboard"]

    # Validate state
    available = df["state"].unique().tolist()
    if state not in available:
        raise ValueError(f"State '{state}' not found. Available: {available}")

    # Override model if requested
    if model_override:
        leaderboard = leaderboard.copy()
        leaderboard.loc[leaderboard["state"] == state, "best_model"] = model_override

    forecast = select_and_forecast(state, steps, df, all_results, leaderboard)
    return forecast


def forecast_all_states(
    steps:   int  = 8,
    context: dict = None
) -> pd.DataFrame:
    """Forecast all 42 states and return combined DataFrame."""
    if context is None:
        raise ValueError("Pass pipeline context from run_full_pipeline()")

    print(f"\n[FORECASTER] Generating {steps}-step forecasts for all states...")
    all_forecasts = []

    states = sorted(context["df"]["state"].unique())
    for i, state in enumerate(states, 1):
        try:
            fc = forecast_state(state, steps, context)
            all_forecasts.append(fc)
            print(f"  [{i:02d}/{len(states)}] ✓ {state}")
        except Exception as e:
            print(f"  [{i:02d}/{len(states)}] ✗ {state}: {e}")

    combined = pd.concat(all_forecasts, ignore_index=True)
    combined["forecast"] = combined["forecast"].round(0).astype(int)

    # Save forecasts
    out_path = MODEL_DIR / "all_forecasts.csv"
    combined.to_csv(out_path, index=False)
    print(f"\n[FORECASTER] All forecasts saved → {out_path}")
    print(f"[FORECASTER] Shape: {combined.shape}")

    return combined


def get_model_summary(context: dict) -> pd.DataFrame:
    """Returns leaderboard summary with RMSE comparison."""
    return context["leaderboard"]


if __name__ == "__main__":
    # Run full pipeline
    context = run_full_pipeline(retrain=False)

    # Forecast single state
    print("\n[TEST] Single state forecast — Texas:")
    fc = forecast_state("Texas", steps=8, context=context)
    print(fc.to_string())

    # Forecast all states
    all_fc = forecast_all_states(steps=8, context=context)
    print("\n[TEST] All states forecast sample:")
    print(all_fc.head(20).to_string())
    print(f"\nTotal forecast rows: {len(all_fc)}")
    print(f"States covered: {all_fc['state'].nunique()}")