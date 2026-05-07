from __future__ import annotations

import pandas as pd


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar-based features from the ds datetime column."""
    out = df.copy()
    out["dayofweek"] = out["ds"].dt.dayofweek
    out["month"] = out["ds"].dt.month
    out["quarter"] = out["ds"].dt.quarter
    out["year"] = out["ds"].dt.year
    return out


def create_lag_features(df: pd.DataFrame, lags: tuple[int, ...] = (1, 7, 14)) -> pd.DataFrame:
    """Create lag features from target column y."""
    out = df.copy()
    for lag in lags:
        out[f"lag_{lag}"] = out["y"].shift(lag)
    return out


def create_rolling_features(df: pd.DataFrame, windows: tuple[int, ...] = (7, 14)) -> pd.DataFrame:
    """Create rolling window statistics for target y."""
    out = df.copy()
    for window in windows:
        out[f"roll_mean_{window}"] = out["y"].rolling(window=window).mean()
        out[f"roll_std_{window}"] = out["y"].rolling(window=window).std()
    return out


def build_supervised_features(
    df: pd.DataFrame,
    lags: tuple[int, ...] = (1, 7, 14),
    windows: tuple[int, ...] = (7, 14),
) -> pd.DataFrame:
    """Build model-ready feature matrix for supervised learning."""
    out = create_time_features(df)
    out = create_lag_features(out, lags=lags)
    out = create_rolling_features(out, windows=windows)
    return out.dropna().reset_index(drop=True)
