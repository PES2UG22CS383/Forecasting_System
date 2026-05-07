from __future__ import annotations

import argparse

import uvicorn

from src.forecaster import Forecaster


def main() -> None:
    parser = argparse.ArgumentParser(description="Forecasting system entry point")
    parser.add_argument("--file", default="data/sales_data.xlsx", help="Path to input Excel file")
    parser.add_argument("--horizon", type=int, default=7, help="Forecast horizon in days")
    parser.add_argument("--model", default=None, help="Optional model: arima, prophet, xgboost, lstm")
    parser.add_argument("--serve-api", action="store_true", help="Run FastAPI server instead of CLI forecast")
    parser.add_argument("--host", default="127.0.0.1", help="Host for API server")
    parser.add_argument("--port", type=int, default=8000, help="Port for API server")
    args = parser.parse_args()

    if args.serve_api:
        uvicorn.run("api.app:app", host=args.host, port=args.port, reload=False)
        return

    forecaster = Forecaster(args.file)
    result = forecaster.run(horizon=args.horizon, preferred_model=args.model)

    print(f"Selected model: {result.selected_model}")
    print("Forecast values:")
    for i, value in enumerate(result.forecast, start=1):
        print(f"Day {i}: {value:.2f}")


if __name__ == "__main__":
    main()
