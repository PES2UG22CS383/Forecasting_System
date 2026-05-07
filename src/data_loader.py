import pandas as pd
import numpy as np
from pathlib import Path

RAW_DATA_PATH = Path("data/sales_data.xlsx")

def load_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    print(f"[INFO] Loading data from {path}...")
    df = pd.read_excel(path)

    # ── 1. Standardise column names ──────────────────────────────────────────
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    # Expected: state, date, total, category

    # ── 2. Parse dates ────────────────────────────────────────────────────────
    df["date"] = pd.to_datetime(df["date"], infer_datetime_format=True)

    # ── 3. Basic type casting ─────────────────────────────────────────────────
    df["total"] = pd.to_numeric(df["total"], errors="coerce")
    df["state"] = df["state"].str.strip().str.title()
    df["category"] = df["category"].str.strip().str.title()

    print(f"[INFO] Raw shape: {df.shape}")
    print(f"[INFO] Date range: {df['date'].min()} → {df['date'].max()}")
    print(f"[INFO] States ({df['state'].nunique()}): {sorted(df['state'].unique())}")
    print(f"[INFO] Categories: {df['category'].unique()}")

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[INFO] Cleaning data...")

    # ── 4. Drop fully empty rows ──────────────────────────────────────────────
    df = df.dropna(how="all")

    # ── 5. Handle missing 'total' values ─────────────────────────────────────
    missing_before = df["total"].isna().sum()
    if missing_before > 0:
        print(f"[WARN] {missing_before} missing 'total' values — filling via forward fill then median")
        df = df.sort_values(["state", "category", "date"])
        df["total"] = (
            df.groupby(["state", "category"])["total"]
            .transform(lambda x: x.fillna(method="ffill").fillna(x.median()))
        )

    # ── 6. Fill missing dates per state+category (create continuous timeline) ─
    df = fill_missing_dates(df)

    # ── 7. Remove duplicates ──────────────────────────────────────────────────
    dupes = df.duplicated(subset=["state", "category", "date"]).sum()
    if dupes > 0:
        print(f"[WARN] {dupes} duplicate rows found — aggregating by sum")
        df = df.groupby(["state", "category", "date"], as_index=False)["total"].sum()

    print(f"[INFO] Clean shape: {df.shape}")
    print(f"[INFO] Missing values after cleaning:\n{df.isna().sum()}")

    return df.sort_values(["state", "category", "date"]).reset_index(drop=True)


def fill_missing_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensures every state+category has a continuous daily date range.
    Missing dates are inserted with NaN total, then forward-filled.
    """
    print("[INFO] Filling missing dates in timeline...")
    global_min = df["date"].min()
    global_max = df["date"].max()
    full_range = pd.date_range(start=global_min, end=global_max, freq="D")

    filled_parts = []
    for (state, category), group in df.groupby(["state", "category"]):
        group = group.set_index("date").reindex(full_range)
        group.index.name = "date"
        group["state"] = state
        group["category"] = category
        # Fill inserted-date totals using forward fill → then median fallback
        group["total"] = group["total"].fillna(method="ffill").fillna(group["total"].median())
        filled_parts.append(group.reset_index())

    return pd.concat(filled_parts, ignore_index=True)


def load_and_clean(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Single entry point — load + clean in one call."""
    df = load_data(path)
    df = clean_data(df)
    return df


# ── Quick sanity check when run directly ─────────────────────────────────────
if __name__ == "__main__":
    df = load_and_clean()
    print("\n[SAMPLE OUTPUT]")
    print(df.head(10).to_string())
    print(f"\nDtypes:\n{df.dtypes}")