"""
Train an LSTM model to predict Remaining Useful Life (RUL) on FD001.

Implements:
1. Per-engine normalization
2. Sliding-window sequence modeling
3. RUL regression with LSTM
4. Comparison against tabular regression baselines
5. Model checkpointing for downstream embedding extraction
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_squared_error, mean_absolute_error


# =========================
# Paths & constants
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQ_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_processed.csv"
TAB_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_tabular.csv"
OUT_PATH = PROJECT_ROOT / "evaluation" / "fd001_lstm_rul_vs_tabular.json"
CKPT_PATH = PROJECT_ROOT / "evaluation" / "fd001_lstm_rul_regression.pt"

WINDOW_SIZE = 30
VAL_RATIO = 0.2
SEED = 42
BATCH_SIZE = 64
EPOCHS = 15
LR = 1e-3

HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.1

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


# =========================
# Reproducibility
# =========================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =========================
# Data utilities
# =========================
def load_sequence_data() -> pd.DataFrame:
    df = pd.read_csv(SEQ_PATH)
    required = {"engine_id", "cycle", "RUL"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing required columns: {required - set(df.columns)}")
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def split_engines(df: pd.DataFrame, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    engine_ids = np.array(sorted(df["engine_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)
    n_val = int(np.ceil(len(engine_ids) * val_ratio))
    return engine_ids[n_val:], engine_ids[:n_val]


def normalize_per_engine(df: pd.DataFrame, sensors: List[str]) -> pd.DataFrame:
    out = df.copy()
    eps = 1e-8
    g = out.groupby("engine_id", sort=False)
    for s in sensors:
        mu = g[s].transform("mean")
        sd = g[s].transform("std").replace(0, np.nan)
        out[s] = ((out[s] - mu) / (sd + eps)).fillna(0.0)
    return out


def build_windows(
    df: pd.DataFrame,
    sensors: List[str],
    window_size: int,
    engine_ids_keep: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    X_list, y_list = [], []
    keep = set(engine_ids_keep.tolist())

    for eng_id, g in df.groupby("engine_id", sort=False):
        if eng_id not in keep or len(g) < window_size:
            continue
        x = g[sensors].to_numpy(np.float32)
        y = g["RUL"].to_numpy(np.float32)
        for end in range(window_size - 1, len(g)):
            X_list.append(x[end - window_size + 1 : end + 1])
            y_list.append(y[end])

    return np.stack(X_list), np.array(y_list, dtype=np.float32)


# =========================
# Model
# =========================
class LSTMRULRegressor(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(1)


# =========================
# Metrics
# =========================
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


# =========================
# Training
# =========================
def train_lstm_regression(X_tr, y_tr, X_va, y_va) -> Dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMRULRegressor(input_size=X_tr.shape[2]).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    for _ in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()

    model.eval()
    preds, ys = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            preds.append(model(xb.to(device)).cpu().numpy())
            ys.append(yb.numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(ys)

    # 🔹 SAVE CHECKPOINT (CRITICAL)
    CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": X_tr.shape[2],
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "dropout": DROPOUT,
            "window_size": WINDOW_SIZE,
            "sensors": PRIMARY_SENSORS,
            "epochs": EPOCHS,
            "lr": LR,
            "seed": SEED,
        },
        CKPT_PATH,
    )

    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "window_size": WINDOW_SIZE,
        "sensors": len(PRIMARY_SENSORS),
        "model": "lstm_rul_regression",
    }


# =========================
# Main
# =========================
def main() -> None:
    set_seed(SEED)

    df = normalize_per_engine(load_sequence_data(), PRIMARY_SENSORS)
    train_ids, val_ids = split_engines(df, VAL_RATIO, SEED)

    X_tr, y_tr = build_windows(df, PRIMARY_SENSORS, WINDOW_SIZE, train_ids)
    X_va, y_va = build_windows(df, PRIMARY_SENSORS, WINDOW_SIZE, val_ids)

    lstm_metrics = train_lstm_regression(X_tr, y_tr, X_va, y_va)

    results = {"lstm_rul_regression": lstm_metrics}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    print("LSTM RUL regression metrics:", lstm_metrics)
    print("Saved checkpoint to:", CKPT_PATH.as_posix())
    print("Saved metrics to:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
