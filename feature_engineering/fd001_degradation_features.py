"""
Tabular degradation feature engineering for NASA C-MAPSS FD001 (or similar C-MAPSS splits).

Creates per-(engine_id, cycle) rolling-window features from selected sensors:
- rolling mean
- rolling standard deviation
- trend slope (linear regression slope within the window)

The resulting features are tabular and can be used with classical ML models.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RollingFeatureConfig:
    """Configuration for rolling degradation features."""

    window: int = 20
    min_periods: int = 1
    center: bool = False  # use trailing window ending at current cycle


def default_informative_sensors() -> List[str]:
    """
    Default sensor subset often found informative in FD001-style EDA.

    Notes:
    - This is a pragmatic default based on common FD001 analyses (and our EDA choices).
    - Override via the `sensors` argument if your EDA selects different sensors.
    """
    return ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_9", "sensor_11"]


def _validate_inputs(df: pd.DataFrame, sensors: Iterable[str]) -> List[str]:
    """Validate required columns and return sensors as a list."""
    required = {"engine_id", "cycle"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    sensors_list = list(sensors)
    sensor_missing = [c for c in sensors_list if c not in df.columns]
    if sensor_missing:
        raise ValueError(f"Missing sensor columns: {sensor_missing}")

    return sensors_list


def rolling_slope(values: np.ndarray) -> float:
    """
    Compute linear trend slope for a 1D window.

    Uses ordinary least squares fit of y ~ a*x + b where x = 0..(n-1).
    Edge cases:
    - If window has < 2 points, slope is 0.0.
    - If all values are NaN, returns NaN.
    """
    y = np.asarray(values, dtype=float)
    y = y[~np.isnan(y)]
    n = y.size
    if n == 0:
        return np.nan
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    # polyfit returns [slope, intercept]
    slope = np.polyfit(x, y, 1)[0]
    return float(slope)


def make_degradation_features(
    df: pd.DataFrame,
    sensors: Optional[Iterable[str]] = None,
    config: RollingFeatureConfig = RollingFeatureConfig(),
    keep_original: bool = True,
) -> pd.DataFrame:
    """
    Create rolling-window degradation features per engine and cycle.

    Parameters
    ----------
    df:
        Input dataframe with at least `engine_id`, `cycle`, and sensor columns.
        Each row should be one engine at one operational cycle.
    sensors:
        Sensor columns to engineer features for. If None, uses `default_informative_sensors()`.
    config:
        Rolling window configuration (window size 20 by default).
    keep_original:
        If True, keep original columns and append engineered features.
        If False, return only identifiers (engine_id, cycle) plus engineered features
        (and any non-sensor columns like RUL/label if present).

    Returns
    -------
    pd.DataFrame
        Dataframe sorted by (engine_id, cycle) with appended feature columns:
        - {sensor}__roll_mean_w{window}
        - {sensor}__roll_std_w{window}
        - {sensor}__roll_slope_w{window}

    Notes
    -----
    - Early cycles are handled via `min_periods` (default 1), so rolling statistics
      use shorter windows until enough history exists.
    - Rolling std uses population std (ddof=0) to be defined for min_periods=1 (std=0).
    """
    sensors_list = _validate_inputs(df, sensors or default_informative_sensors())

    # Ensure deterministic rolling by sorting
    out = df.sort_values(["engine_id", "cycle"]).copy()

    gb = out.groupby("engine_id", sort=False)

    feature_cols: List[str] = []

    for s in sensors_list:
        roll = gb[s].rolling(
            window=config.window,
            min_periods=config.min_periods,
            center=config.center,
        )

        mean_col = f"{s}__roll_mean_w{config.window}"
        std_col = f"{s}__roll_std_w{config.window}"
        slope_col = f"{s}__roll_slope_w{config.window}"

        # rolling aggregates produce a Series with a MultiIndex; reset the group level
        out[mean_col] = roll.mean().reset_index(level=0, drop=True)
        out[std_col] = roll.std(ddof=0).reset_index(level=0, drop=True)

        # Trend slope via rolling apply
        out[slope_col] = roll.apply(rolling_slope, raw=True).reset_index(level=0, drop=True)

        feature_cols.extend([mean_col, std_col, slope_col])

    if keep_original:
        return out

    # Keep identifiers plus engineered features and any targets if present
    keep = ["engine_id", "cycle"] + [c for c in ["RUL", "label"] if c in out.columns] + feature_cols
    return out[keep]


def aggregate_per_engine_window(
    featured_df: pd.DataFrame,
    window: int = 20,
    step: int = 1,
) -> pd.DataFrame:
    """
    Aggregate already-featured rows into fixed windows per engine.

    Interpretation:
    - Each output row corresponds to a trailing window ending at a specific cycle.
    - `step` controls how often to sample windows (e.g., step=5 keeps every 5th cycle).

    Parameters
    ----------
    featured_df:
        Dataframe containing `engine_id`, `cycle`, and engineered feature columns
        (e.g., output of `make_degradation_features`).
    window:
        Window size used to generate features (kept for metadata/consistency; not recomputed here).
    step:
        Keep only cycles where (cycle % step == 0) to reduce rows and correlation.

    Returns
    -------
    pd.DataFrame
        Subsampled per-engine rows suitable as "engine-window" instances.
    """
    df = featured_df.sort_values(["engine_id", "cycle"]).copy()
    if step > 1:
        df = df[df["cycle"] % step == 0].copy()
    df.attrs["window"] = window
    df.attrs["step"] = step
    return df

