"""
FD001 time-series windowing utilities for LSTM models (PyTorch).

What this module provides:
- Sliding-window creation per engine (e.g., 30 cycles per sample)
- Sample tensor shape: (window_size, num_selected_sensors)
- Label aligned to the LAST timestep of each window (typical for RUL / failure-soon targets)
- Engine-wise train/validation split to avoid leakage
- A PyTorch Dataset for (X, y) pairs

Assumptions:
- Input rows represent one engine at one cycle.
- Dataframe contains columns: engine_id, cycle, sensor_1..sensor_21 (plus optional target col).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class WindowConfig:
    """Configuration for sliding windows."""
    window_size: int = 30
    stride: int = 1
    min_cycles: int = 30  # engines with fewer cycles are skipped


def default_selected_sensors() -> List[str]:
    """
    Default sensor subset commonly used for FD001 LSTM baselines.
    Override as needed based on your EDA / feature selection.
    """
    return ["sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_9", "sensor_11"]


def add_train_rul(train_df: pd.DataFrame) -> pd.DataFrame:
    """Train RUL per row: max_cycle(engine) - cycle."""
    df = train_df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df


def add_binary_label_from_rul(df: pd.DataFrame, threshold: int = 30) -> pd.DataFrame:
    """Binary label: 1 if RUL <= threshold else 0."""
    out = df.copy()
    if "RUL" not in out.columns:
        raise ValueError("Expected column 'RUL' to create binary label.")
    out["label"] = (out["RUL"] <= threshold).astype(int)
    return out


def train_val_split_by_engine(
    df: pd.DataFrame,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split engine_ids into train/val sets to prevent temporal leakage.

    Returns
    -------
    (train_engine_ids, val_engine_ids)
    """
    engine_ids = np.array(sorted(df["engine_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)

    n_val = int(np.ceil(len(engine_ids) * val_ratio))
    val_ids = engine_ids[:n_val]
    train_ids = engine_ids[n_val:]
    return train_ids, val_ids


def build_sliding_windows(
    df: pd.DataFrame,
    sensors: Iterable[str],
    target_col: str,
    config: WindowConfig = WindowConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows per engine and align labels to the last timestep of each window.

    Parameters
    ----------
    df:
        Dataframe with at least `engine_id`, `cycle`, sensor columns, and `target_col`.
    sensors:
        Sensor columns used as model inputs.
    target_col:
        Column to use as the label (e.g., "RUL" for regression or "label" for classification).
    config:
        Window configuration.

    Returns
    -------
    X, y
      - X: (num_samples, window_size, num_sensors) float32
      - y: (num_samples,) float32 for regression, or int64 for classification depending on target dtype
    """
    sensors = list(sensors)
    required = {"engine_id", "cycle", target_col, *sensors}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.sort_values(["engine_id", "cycle"]).copy()

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []

    for eng_id, g in df.groupby("engine_id", sort=False):
        g = g.sort_values("cycle")
        if len(g) < config.min_cycles or len(g) < config.window_size:
            continue

        x = g[sensors].to_numpy(dtype=np.float32)
        y = g[target_col].to_numpy()

        # Sliding windows
        for end in range(config.window_size - 1, len(g), config.stride):
            start = end - config.window_size + 1
            X_list.append(x[start : end + 1])
            y_list.append(y[end])  # label aligned to LAST timestep

    if not X_list:
        raise ValueError("No windows were created. Check window_size/min_cycles and input data.")

    X_out = np.stack(X_list).astype(np.float32)

    # Choose y dtype: classification targets are typically integers
    y_arr = np.array(y_list)
    if np.issubdtype(y_arr.dtype, np.integer):
        y_out = y_arr.astype(np.int64)
    else:
        y_out = y_arr.astype(np.float32)

    return X_out, y_out


class FD001WindowDataset(Dataset):
    """
    PyTorch Dataset for FD001 sliding-window samples.

    Each item:
      X: torch.FloatTensor of shape (window_size, num_sensors)
      y: torch tensor scalar (float32 for regression, int64 for classification)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        if X.ndim != 3:
            raise ValueError(f"Expected X to be 3D (N, T, F), got shape {X.shape}")
        if y.ndim != 1 or y.shape[0] != X.shape[0]:
            raise ValueError(f"Expected y to be 1D with len N={X.shape[0]}, got shape {y.shape}")

        self.X = torch.from_numpy(X).float()
        if np.issubdtype(y.dtype, np.integer):
            self.y = torch.from_numpy(y).long()
        else:
            self.y = torch.from_numpy(y).float()

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def prepare_lstm_datasets(
    train_df: pd.DataFrame,
    sensors: Optional[Iterable[str]] = None,
    target_col: str = "RUL",
    val_ratio: float = 0.2,
    seed: int = 42,
    config: WindowConfig = WindowConfig(),
) -> Tuple[FD001WindowDataset, FD001WindowDataset]:
    """
    Convenience helper: split by engine_id, build windows, and return PyTorch Datasets.

    Typical usage:
    - For regression: ensure train_df has RUL (e.g., via add_train_rul), set target_col="RUL"
    - For classification: ensure train_df has label column, set target_col="label"
    """
    sensors = list(sensors) if sensors is not None else default_selected_sensors()

    train_ids, val_ids = train_val_split_by_engine(train_df, val_ratio=val_ratio, seed=seed)

    df_train = train_df[train_df["engine_id"].isin(train_ids)].copy()
    df_val = train_df[train_df["engine_id"].isin(val_ids)].copy()

    X_tr, y_tr = build_sliding_windows(df_train, sensors=sensors, target_col=target_col, config=config)
    X_va, y_va = build_sliding_windows(df_val, sensors=sensors, target_col=target_col, config=config)

    return FD001WindowDataset(X_tr, y_tr), FD001WindowDataset(X_va, y_va)

