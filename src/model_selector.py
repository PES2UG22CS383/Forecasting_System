import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODEL_DIR = Path("models")


def load_all_results() -> dict:
    """Load saved results from all 4 models."""
    print("[MODEL SELECTOR] Loading saved model results...")

    results = {}

    # ARIMA
    arima_path = MODEL_DIR / "arima_results.pkl"
    if arima_path.exists():
        results["arima"] = joblib.load(arima_path)
        print(f"  ✓ ARIMA loaded ({len(results['arima'])} states)")
    else:
        print("  ✗ ARIMA results not found")

    # Prophet
    prophet_path = MODEL_DIR / "prophet_results.pkl"
    if prophet_path.exists():
        results["prophet"] = joblib.load(prophet_path)
        print(f"  ✓ Prophet loaded ({len(results['prophet'])} states)")
    else:
        print("  ✗ Prophet results not found")

    # XGBoost
    xgb_path = MODEL_DIR / "xgboost_results.pkl"
    if xgb_path.exists():
        results["xgboost"] = joblib.load(xgb_path)
        print(f"  ✓ XGBoost loaded")
    else:
        print("  ✗ XGBoost results not found")

    # LSTM
    lstm_path = MODEL_DIR / "lstm_meta.pkl"
    if lstm_path.exists():
        results["lstm"] = joblib.load(lstm_path)
        print(f"  ✓ LSTM loaded")
    else:
        print("  ✗ LSTM results not found")

    return results


def build_leaderboard(results: dict) -> pd.DataFrame:
    """
    Build a per-state leaderboard comparing RMSE across all models.
    Returns DataFrame with best model per state.
    """
    print("\n[MODEL SELECTOR] Building leaderboard...")

    # Collect all states
    all_states = set()
    if "arima"   in results: all_states |= set(results["arima"].keys())
    if "prophet" in results: all_states |= set(results["prophet"].keys())
    if "xgboost" in results: all_states |= set(results["xgboost"].get("state_rmses", {}).keys())
    if "lstm"    in results: all_states |= set(results["lstm"].get("state_rmses", {}).keys())

    rows = []
    for state in sorted(all_states):
        row = {"state": state}

        # ARIMA RMSE
        if "arima" in results and state in results["arima"]:
            row["arima_rmse"] = results["arima"][state].get("rmse", np.inf)
        else:
            row["arima_rmse"] = np.inf

        # Prophet RMSE
        if "prophet" in results and state in results["prophet"]:
            row["prophet_rmse"] = results["prophet"][state].get("rmse", np.inf)
        else:
            row["prophet_rmse"] = np.inf

        # XGBoost RMSE
        if "xgboost" in results:
            row["xgboost_rmse"] = results["xgboost"].get(
                "state_rmses", {}
            ).get(state, np.inf)
        else:
            row["xgboost_rmse"] = np.inf

        # LSTM RMSE
        if "lstm" in results:
            row["lstm_rmse"] = results["lstm"].get(
                "state_rmses", {}
            ).get(state, np.inf)
        else:
            row["lstm_rmse"] = np.inf

        # Pick best model
        model_rmses = {
            "arima":   row["arima_rmse"],
            "prophet": row["prophet_rmse"],
            "xgboost": row["xgboost_rmse"],
            "lstm":    row["lstm_rmse"]
        }
        best_model      = min(model_rmses, key=model_rmses.get)
        row["best_model"] = best_model
        row["best_rmse"]  = model_rmses[best_model]

        rows.append(row)

    df = pd.DataFrame(rows)

    # Summary
    print("\n[MODEL SELECTOR] Best model per state:")
    print("-" * 75)
    print(f"{'State':<22} {'ARIMA':>12} {'Prophet':>12} {'XGBoost':>12} {'LSTM':>12} {'BEST':<10}")
    print("-" * 75)
    for _, row in df.iterrows():
        print(
            f"{row['state']:<22} "
            f"{row['arima_rmse']:>12.0f} "
            f"{row['prophet_rmse']:>12.0f} "
            f"{row['xgboost_rmse']:>12.0f} "
            f"{row['lstm_rmse']:>12.0f} "
            f"{row['best_model'].upper():<10}"
        )

    print("-" * 75)
    print("\n[MODEL SELECTOR] Win count per model:")
    win_counts = df["best_model"].value_counts()
    for model, count in win_counts.items():
        print(f"  {model.upper():<10} wins: {count} states")

    # Save leaderboard
    df.to_csv(MODEL_DIR / "leaderboard.csv", index=False)
    joblib.dump(df, MODEL_DIR / "leaderboard.pkl")
    print(f"\n[MODEL SELECTOR] Leaderboard saved → {MODEL_DIR / 'leaderboard.csv'}")

    return df


def get_best_model_for_state(state: str, leaderboard: pd.DataFrame) -> str:
    """Returns best model name for a given state."""
    row = leaderboard[leaderboard["state"] == state]
    if row.empty:
        return "xgboost"  # safe default
    return row.iloc[0]["best_model"]


def select_and_forecast(
    state:       str,
    steps:       int,
    df:          pd.DataFrame,
    all_results: dict,
    leaderboard: pd.DataFrame
) -> pd.DataFrame:
    """
    Pick best model for state and return its forecast.
    Falls back to next best if primary fails.
    """
    best_model = get_best_model_for_state(state, leaderboard)
    print(f"  [{state}] Best model: {best_model.upper()}")

    try:
        if best_model == "arima":
            from src.models.arima_model import predict_arima
            result   = all_results["arima"][state]
            forecast = predict_arima(result, steps=steps)
            last_date = df[df["state"] == state]["date"].max()
            gaps      = df[df["state"] == state]["date"].diff().dt.days.dropna()
            step_days = int(gaps.median()) if len(gaps) > 0 else 24
            dates = pd.date_range(
                start=last_date + pd.Timedelta(days=step_days),
                periods=steps,
                freq=f"{step_days}D"
            )
            return pd.DataFrame({
                "state":    state,
                "date":     dates,
                "forecast": forecast.values,
                "model":    "arima"
            })

        elif best_model == "prophet":
            from src.models.prophet_model import predict_prophet
            result   = all_results["prophet"][state]
            forecast = predict_prophet(result, steps=steps)
            forecast["state"] = state
            forecast["model"] = "prophet"
            return forecast.rename(columns={"ds": "date", "yhat": "forecast"})[
                ["state", "date", "forecast", "model"]
            ]

        elif best_model == "xgboost":
            from src.models.xgboost_model import predict_xgboost
            forecast = predict_xgboost(all_results["xgboost"], df, state, steps)
            forecast["model"] = "xgboost"
            return forecast

        elif best_model == "lstm":
            from src.models.lstm_model import predict_lstm
            from tensorflow.keras.models import load_model
            lstm_result = {
                **all_results["lstm"],
                "model": load_model(MODEL_DIR / "lstm_model.keras")
            }
            forecast = predict_lstm(lstm_result, df, state, steps)
            forecast["model"] = "lstm"
            return forecast

    except Exception as e:
        print(f"  [WARN] {best_model} failed for {state}: {e} — falling back to XGBoost")
        from src.models.xgboost_model import predict_xgboost
        forecast = predict_xgboost(all_results["xgboost"], df, state, steps)
        forecast["model"] = "xgboost_fallback"
        return forecast


if __name__ == "__main__":
    from src.data_loader import load_and_clean
    from src.feature_engineering import engineer_features, train_val_split

    df         = load_and_clean()
    df         = engineer_features(df)
    train, val = train_val_split(df)

    all_results = load_all_results()
    leaderboard = build_leaderboard(all_results)

    print("\n[MODEL SELECTOR] Sample forecast for 3 states:")
    for state in ["Texas", "Vermont", "California"]:
        fc = select_and_forecast(state, 8, df, all_results, leaderboard)
        print(f"\n{state}:")
        print(fc.to_string())