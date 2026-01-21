"""
Create tabular degradation features from processed FD001 training data.

Steps:
1. Load data/processed/train_fd001_processed.csv.
2. Use primary sensors:
   sensor_11, sensor_4, sensor_12, sensor_7,
   sensor_15, sensor_21, sensor_20, sensor_17.
3. Use a rolling window of 20 cycles per engine.
4. Compute for each sensor: rolling mean, rolling std, degradation slope (linear regression).
5. Aggregate features per engine-window.
6. Preserve engine_id, cycle, RUL, and label.
7. Save engineered features to data/processed/train_fd001_tabular.csv.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_processed.csv"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_tabular.csv"

WINDOW = 20
MIN_PERIODS = 1

PRIMARY_SENSORS: List[str] = [
    "sensor_11",
    "sensor_4",
    "sensor_12",
    "sensor_7",
    "sensor_15",
    "sensor_21",
    "sensor_20",
    "sensor_17",
]


def load_processed_train() -> pd.DataFrame:
    """Load processed FD001 training data."""
    df = pd.read_csv(INPUT_PATH)
    required = {"engine_id", "cycle", "RUL", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in processed train: {missing}")
    sensor_missing = [s for s in PRIMARY_SENSORS if s not in df.columns]
    if sensor_missing:
        raise ValueError(f"Missing required sensor columns: {sensor_missing}")
    return df


def rolling_slope(values: np.ndarray) -> float:
    """
    Degradation slope via linear regression within the window.

    Uses OLS fit y ~ a*x + b where x = 0..(n-1).
    """
    y = np.asarray(values, dtype=float)
    y = y[~np.isnan(y)]
    n = y.size
    if n == 0:
        return np.nan
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    return float(np.polyfit(x, y, 1)[0])


def make_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create rolling-window tabular features per (engine_id, cycle) for primary sensors.
    """
    df = df.sort_values(["engine_id", "cycle"]).copy()
    gb = df.groupby("engine_id", sort=False)

    feature_cols = []

    for s in PRIMARY_SENSORS:
        roll = gb[s].rolling(window=WINDOW, min_periods=MIN_PERIODS)

        mean_col = f"{s}__roll_mean_w{WINDOW}"
        std_col = f"{s}__roll_std_w{WINDOW}"
        slope_col = f"{s}__roll_slope_w{WINDOW}"

        df[mean_col] = roll.mean().reset_index(level=0, drop=True)
        df[std_col] = roll.std(ddof=0).reset_index(level=0, drop=True)
        df[slope_col] = roll.apply(rolling_slope, raw=True).reset_index(level=0, drop=True)

        feature_cols.extend([mean_col, std_col, slope_col])

    keep_cols = ["engine_id", "cycle", "RUL", "label"] + feature_cols
    return df[keep_cols]


def main() -> None:
    df = load_processed_train()
    feats_df = make_tabular_features(df)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    feats_df.to_csv(OUT_PATH, index=False)

    print("Tabular features shape:", feats_df.shape)
    print("Saved to:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()

