import pandas as pd
import numpy as np
from pathlib import Path

RAW_DATA_PATH = Path("data/sales_data.csv")


def load_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    print(f"[INFO] Loading data from {path}...")
    df = pd.read_csv(path)

    # Standardise column names
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Parse dates
    df["date"] = pd.to_datetime(df["date"])

    # Cast types
    df["total"]    = pd.to_numeric(df["total"], errors="coerce")
    df["state"]    = df["state"].str.strip().str.title()
    df["category"] = df["category"].str.strip().str.title()

    print(f"[INFO] Raw shape     : {df.shape}")
    print(f"[INFO] Date range    : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"[INFO] States ({df['state'].nunique()}): {sorted(df['state'].unique())}")
    print(f"[INFO] Categories    : {df['category'].unique().tolist()}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[INFO] Cleaning data...")

    # Drop fully empty rows
    df = df.dropna(how="all")

    # Remove duplicates — keep first
    dupes = df.duplicated(subset=["state", "category", "date"]).sum()
    if dupes > 0:
        print(f"[WARN] {dupes} duplicate rows removed")
        df = df.drop_duplicates(subset=["state", "category", "date"], keep="first")

    # Fill missing totals within each state group
    missing = df["total"].isna().sum()
    if missing > 0:
        print(f"[WARN] {missing} missing totals — forward filling")
        df = df.sort_values(["state", "category", "date"])
        df["total"] = (
            df.groupby(["state", "category"])["total"]
            .transform(lambda x: x.ffill().bfill().fillna(x.median()))
        )

    df = df.sort_values(["state", "category", "date"]).reset_index(drop=True)

    print(f"[INFO] Clean shape   : {df.shape}")
    print(f"[INFO] Missing values:\n{df.isna().sum()}")

    # ── Data frequency analysis ───────────────────────────────────────────────
    sample_state = df["state"].iloc[0]
    state_dates  = df[df["state"] == sample_state]["date"].sort_values()
    median_gap   = state_dates.diff().dt.days.median()
    print(f"\n[INFO] Median gap between observations ({sample_state}): {median_gap} days")
    print(f"[INFO] Approx frequency: every {int(median_gap)} days (~bi-weekly/monthly)")
    print(f"[INFO] Rows per state  : ~{len(state_dates)}")

    return df


def load_and_clean(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    df = load_data(path)
    df = clean_data(df)
    return df


if __name__ == "__main__":
    df = load_and_clean()
    print("\n[SAMPLE OUTPUT]")
    print(df.head(15).to_string())
    print(f"\nDtypes:\n{df.dtypes}")

    # Show actual values per state
    print("\n[INFO] Alabama actual data:")
    print(df[df["state"] == "Alabama"].head(10).to_string())