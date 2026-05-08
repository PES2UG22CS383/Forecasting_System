import pandas as pd
import numpy as np
import holidays
from pathlib import Path


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Day of week, month, quarter, year, week of year."""
    df["day_of_week"]  = df["date"].dt.dayofweek          # 0=Mon, 6=Sun
    df["day_of_month"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["month"]        = df["date"].dt.month
    df["quarter"]      = df["date"].dt.quarter
    df["year"]         = df["date"].dt.year

    # Cyclical encoding for month and day_of_week (helps models understand circularity)
    df["month_sin"]   = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]   = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"]     = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"]     = np.cos(2 * np.pi * df["day_of_week"] / 7)

    return df


def add_holiday_flag(df: pd.DataFrame) -> pd.DataFrame:
    """US federal holiday flag."""
    us_holidays = holidays.US(years=df["date"].dt.year.unique().tolist())
    df["is_holiday"] = df["date"].isin(us_holidays).astype(int)

    # Days to nearest holiday (useful feature)
    holiday_dates = pd.to_datetime(sorted(us_holidays.keys()))
    def days_to_nearest_holiday(date):
        diffs = (holiday_dates - date).days
        return int(np.abs(diffs).min())

    df["days_to_holiday"] = df["date"].apply(days_to_nearest_holiday)
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lag features per state.
    Since data is ~monthly, lags of 1, 2, 3, 6 observations make sense.
    Also add t-7, t-30 in days for reference.
    """
    df = df.sort_values(["state", "date"]).reset_index(drop=True)

    for lag in [1, 2, 3, 6]:
        df[f"lag_{lag}"] = (
            df.groupby("state")["total"]
            .shift(lag)
        )

    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rolling mean and std over windows of 3 and 6 observations per state.
    min_periods=1 avoids NaNs at the start.
    """
    df = df.sort_values(["state", "date"]).reset_index(drop=True)

    for window in [3, 6]:
        df[f"rolling_mean_{window}"] = (
            df.groupby("state")["total"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        df[f"rolling_std_{window}"] = (
            df.groupby("state")["total"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std().fillna(0))
        )

    return df


def add_trend_features(df: pd.DataFrame) -> pd.DataFrame:
    """Observation index per state (captures trend over time)."""
    df = df.sort_values(["state", "date"]).reset_index(drop=True)
    df["time_idx"] = df.groupby("state").cumcount()

    # Expanding mean per state (long-run average up to that point)
    df["expanding_mean"] = (
        df.groupby("state")["total"]
        .transform(lambda x: x.shift(1).expanding(min_periods=1).mean())
    )

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Master function — applies all feature engineering steps."""
    print("[INFO] Engineering features...")

    df = add_time_features(df)
    print("  ✓ Time features added")

    df = add_holiday_flag(df)
    print("  ✓ Holiday flags added")

    df = add_lag_features(df)
    print("  ✓ Lag features added")

    df = add_rolling_features(df)
    print("  ✓ Rolling features added")

    df = add_trend_features(df)
    print("  ✓ Trend features added")

    print(f"\n[INFO] Feature matrix shape : {df.shape}")
    print(f"[INFO] Features created     : {df.shape[1] - 4} new columns")  # minus original 4
    print(f"[INFO] NaN summary:\n{df.isna().sum()[df.isna().sum() > 0]}")
    print(f"\n[INFO] All columns: {df.columns.tolist()}")

    return df


def get_feature_columns() -> list:
    """Returns list of feature column names used for ML models."""
    return [
        "day_of_week", "day_of_month", "week_of_year",
        "month", "quarter", "year",
        "month_sin", "month_cos", "dow_sin", "dow_cos",
        "is_holiday", "days_to_holiday",
        "lag_1", "lag_2", "lag_3", "lag_6",
        "rolling_mean_3", "rolling_mean_6",
        "rolling_std_3", "rolling_std_6",
        "time_idx", "expanding_mean"
    ]


def train_val_split(df: pd.DataFrame, val_periods: int = 8):
    """
    Time-series aware split — no data leakage.
    Last `val_periods` observations per state go to validation.
    val_periods=8 matches our forecast horizon of 8 weeks.
    """
    train_parts = []
    val_parts   = []

    for state, group in df.groupby("state"):
        group = group.sort_values("date")
        train_parts.append(group.iloc[:-val_periods])
        val_parts.append(group.iloc[-val_periods:])

    train = pd.concat(train_parts, ignore_index=True)
    val   = pd.concat(val_parts,   ignore_index=True)

    print(f"\n[INFO] Train shape : {train.shape} | "
          f"Date range: {train['date'].min().date()} → {train['date'].max().date()}")
    print(f"[INFO] Val shape   : {val.shape}   | "
          f"Date range: {val['date'].min().date()} → {val['date'].max().date()}")

    return train, val


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data_loader import load_and_clean

    df = load_and_clean()
    df = engineer_features(df)

    print("\n[SAMPLE — Alabama with features]")
    cols = ["state", "date", "total", "lag_1", "lag_2",
            "rolling_mean_3", "month", "is_holiday", "time_idx"]
    print(df[df["state"] == "Alabama"][cols].head(10).to_string())

    train, val = train_val_split(df)
    print(f"\n[SPLIT DONE] Train: {len(train)} rows | Val: {len(val)} rows")