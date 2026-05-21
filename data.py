# data.py
"""
Dataset loader for the BMS project.
Loads battery_data.csv and returns a clean DataFrame.
Used by training.py during model training.
"""

import os
import pandas as pd
import numpy as np

DATA_FILE = "battery_data.csv"

# Required columns for the original 3-feature dataset
REQUIRED_COLS_BASIC = {"voltage", "current", "temperature", "soc"}


def load_dataset(path: str = DATA_FILE) -> pd.DataFrame:
    """
    Load and validate the battery dataset CSV.
    Handles both the old 3-column format and the new NASA-style multi-cycle format.
    Returns a clean pandas DataFrame ready for feature engineering.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found: {os.path.abspath(path)}\n"
            f"Run: python nasa_data.py   to generate a fresh dataset."
        )

    df = pd.read_csv(path)

    # ── Validate required columns ─────────────────────────────────────────
    missing = REQUIRED_COLS_BASIC - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    # ── Drop rows with nulls in critical columns ───────────────────────────
    df = df.dropna(subset=list(REQUIRED_COLS_BASIC))

    # ── Clip to physical limits ────────────────────────────────────────────
    df["voltage"]     = df["voltage"].clip(2.0, 5.0)
    df["current"]     = df["current"].clip(-15.0, 15.0)
    df["temperature"] = df["temperature"].clip(-20.0, 100.0)
    df["soc"]         = df["soc"].clip(0.0, 1.0)

    if "soh" in df.columns:
        df["soh"] = df["soh"].clip(0.60, 1.0)

    # ── Fill optional columns with defaults if absent ──────────────────────
    if "cycle" not in df.columns:
        df["cycle"] = 0

    if "c_rate" not in df.columns:
        df["c_rate"] = (df["current"].abs() / 3.0).clip(0, 5)

    # ── Remove obvious duplicates ──────────────────────────────────────────
    df = df.drop_duplicates()

    print(f"✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    if "cycle" in df.columns:
        print(f"   Cycles: {int(df['cycle'].max()) + 1} | "
              f"SoC: {df['soc'].min():.2f}–{df['soc'].max():.2f} | "
              f"SoH: {df['soh'].min():.3f}–{df['soh'].max():.3f}" if "soh" in df.columns
              else f"SoC: {df['soc'].min():.2f}–{df['soc'].max():.2f}")

    return df.reset_index(drop=True)


def dataset_summary(path: str = DATA_FILE) -> dict:
    """Return a summary dict about the dataset — useful for dashboard display."""
    if not os.path.exists(path):
        return {"exists": False}

    df = load_dataset(path)
    return {
        "exists":       True,
        "rows":         len(df),
        "columns":      list(df.columns),
        "cycles":       int(df["cycle"].max()) + 1 if "cycle" in df.columns else 1,
        "soc_min":      round(df["soc"].min(), 3),
        "soc_max":      round(df["soc"].max(), 3),
        "soh_min":      round(df["soh"].min(), 3) if "soh" in df.columns else None,
        "soh_max":      round(df["soh"].max(), 3) if "soh" in df.columns else None,
        "v_min":        round(df["voltage"].min(), 3),
        "v_max":        round(df["voltage"].max(), 3),
        "temp_min":     round(df["temperature"].min(), 1),
        "temp_max":     round(df["temperature"].max(), 1),
        "nasa_style":   "cycle" in df.columns and df["cycle"].max() > 1,
    }


if __name__ == "__main__":
    summary = dataset_summary()
    print("\nDataset Summary:")
    for k, v in summary.items():
        print(f"  {k:<14}: {v}")