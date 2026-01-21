"""
Common utilities for FD001 tabular ML baselines.

Pipeline:
1) Load FD001 train split
2) Compute RUL and binary label (failure soon) from RUL threshold
3) Generate rolling-window tabular features (mean/std/slope)
4) Engine-wise train/validation split (prevents leakage)
5) Metrics + confusion matrix plotting + metrics saving
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from eda.load_fd001 import load_fd001
from feature_engineering.fd001_degradation_features import (
    RollingFeatureConfig,
    default_informative_sensors,
    make_degradation_features,
)


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration for FD001 tabular baselines."""

    data_path: Path = Path("data/raw")
    rul_threshold: int = 30
    rolling_window: int = 20
    val_ratio: float = 0.2
    seed: int = 42


def add_train_rul_and_label(train_df: pd.DataFrame, rul_threshold: int) -> pd.DataFrame:
    """Add RUL and binary label to FD001 train rows."""
    df = train_df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    df["label"] = (df["RUL"] <= rul_threshold).astype(int)
    return df


def split_engines(df: pd.DataFrame, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Engine-wise train/val split (prevents leakage across time)."""
    engine_ids = np.array(sorted(df["engine_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)
    n_val = int(np.ceil(len(engine_ids) * val_ratio))
    val_ids = engine_ids[:n_val]
    train_ids = engine_ids[n_val:]
    return train_ids, val_ids


def build_tabular_dataset(cfg: BaselineConfig) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """
    Build tabular feature matrices for train/val using only FD001 train split.

    Returns
    -------
    (train_table, val_table, feature_cols)
      train_table/val_table include: engine_id, cycle, RUL, label, and engineered feature columns.
    """
    train_df, _, _ = load_fd001(cfg.data_path)
    train_df = add_train_rul_and_label(train_df, cfg.rul_threshold)

    sensors = default_informative_sensors()
    feat_cfg = RollingFeatureConfig(window=cfg.rolling_window, min_periods=1, center=False)

    featured = make_degradation_features(train_df, sensors=sensors, config=feat_cfg, keep_original=False)

    feature_cols = [c for c in featured.columns if "__roll_" in c]

    train_ids, val_ids = split_engines(featured, cfg.val_ratio, cfg.seed)
    train_table = featured[featured["engine_id"].isin(train_ids)].copy()
    val_table = featured[featured["engine_id"].isin(val_ids)].copy()

    return train_table, val_table, feature_cols


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ROC-AUC, Precision, Recall, F1 at a fixed threshold."""
    from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def plot_and_save_confusion_matrix(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
    title: str,
    out_path: Path,
) -> None:
    """Plot and save confusion matrix as a PNG."""
    from sklearn.metrics import confusion_matrix

    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(4.8, 4.2))
    ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, square=True)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["0", "1"], rotation=0)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_metrics(metrics: Dict[str, float], out_path: Path) -> None:
    """Save metrics dict to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

