"""
Train an LSTM-based time-series model for FD001 failure prediction.

Steps:
1. Load processed FD001 data (before tabular aggregation):
   data/processed/train_fd001_processed.csv
2. Use primary sensors:
   sensor_11, sensor_4, sensor_12, sensor_7,
   sensor_15, sensor_21, sensor_20, sensor_17.
3. Create sliding windows of 30 cycles per engine.
4. Use an LSTM encoder followed by a classification head.
5. Train with class imbalance handling (pos_weight in BCEWithLogitsLoss).
6. Evaluate on a validation set using ROC-AUC, Precision, Recall, F1.
7. Compare performance against tabular ML baselines (if metrics available).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_processed.csv"
TABULAR_METRICS_PATH = PROJECT_ROOT / "evaluation" / "fd001_tabular_baselines.json"

EVAL_DIR = PROJECT_ROOT / "evaluation"

WINDOW_SIZE = 30
VAL_RATIO = 0.2
SEED = 42
BATCH_SIZE = 64
EPOCHS = 10
LR = 1e-3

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
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def train_val_split_by_engine(df: pd.DataFrame, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Engine-wise split to avoid temporal leakage."""
    engine_ids = np.array(sorted(df["engine_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)
    n_val = int(np.ceil(len(engine_ids) * val_ratio))
    val_ids = engine_ids[:n_val]
    train_ids = engine_ids[n_val:]
    return train_ids, val_ids


def build_sliding_windows(
    df: pd.DataFrame,
    sensors: List[str],
    window_size: int,
    engine_ids_keep: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows per engine and align labels to the last timestep.

    Returns
    -------
    X: (N, T, F)
    y: (N,)
    """
    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    for eng_id, group in df.groupby("engine_id", sort=False):
        if eng_id not in engine_ids_keep:
            continue
        g = group.sort_values("cycle")
        if len(g) < window_size:
            continue
        x = g[sensors].to_numpy(dtype=np.float32)
        y = g["label"].to_numpy(dtype=np.int64)
        for end in range(window_size - 1, len(g)):
            start = end - window_size + 1
            X_list.append(x[start : end + 1])
            y_list.append(int(y[end]))

    if not X_list:
        raise ValueError("No sliding windows created; check window_size and data length.")

    X = np.stack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int64)
    return X, y


class LSTMFailureClassifier(nn.Module):
    """LSTM encoder followed by a classification head."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        _, (h, _) = self.lstm(x)
        z = h[-1]  # (B, H)
        logits = self.head(z).squeeze(1)  # (B,)
        return logits


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ROC-AUC, Precision, Recall, F1 at threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    pos_weight: float,
) -> Tuple[np.ndarray, np.ndarray]:
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    for _ in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device).float()
            yb = yb.to(device).float()
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()

    model.eval()
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device).float()
            logits = model(xb)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(yb.numpy())

    y_val = np.concatenate(all_labels).astype(np.int64)
    y_prob = np.concatenate(all_probs).ravel()
    return y_val, y_prob


def load_tabular_baseline_metrics(path: Path) -> Dict[str, Dict[str, float]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    df = load_processed_train()

    train_ids, val_ids = train_val_split_by_engine(df, VAL_RATIO, SEED)

    X_tr, y_tr = build_sliding_windows(df, PRIMARY_SENSORS, WINDOW_SIZE, train_ids)
    X_va, y_va = build_sliding_windows(df, PRIMARY_SENSORS, WINDOW_SIZE, val_ids)

    train_ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    val_ds = TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Class imbalance handling: pos_weight = N_neg / N_pos
    n_pos = (y_tr == 1).sum()
    n_neg = (y_tr == 0).sum()
    pos_weight = float(n_neg / max(n_pos, 1))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMFailureClassifier(input_size=len(PRIMARY_SENSORS))

    y_val, y_prob = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=EPOCHS,
        lr=LR,
        pos_weight=pos_weight,
    )

    lstm_metrics = compute_metrics(y_val, y_prob, threshold=0.5)
    lstm_metrics.update(
        {
            "model": "lstm_time_series",
            "window_size": WINDOW_SIZE,
            "val_ratio": VAL_RATIO,
            "seed": SEED,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
        }
    )

    # Compare with tabular baselines if available
    baselines = load_tabular_baseline_metrics(TABULAR_METRICS_PATH)
    comparison = {"lstm_time_series": lstm_metrics}
    comparison.update({f"tabular_{k}": v for k, v in baselines.items()})

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_metrics = EVAL_DIR / "fd001_lstm_vs_tabular.json"
    with out_metrics.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2, sort_keys=True)

    print("LSTM metrics:", lstm_metrics)
    if baselines:
        print("Tabular baselines:", baselines)
    else:
        print("No tabular baseline metrics found at:", TABULAR_METRICS_PATH.as_posix())
    print("Saved comparison metrics to:", out_metrics.as_posix())


if __name__ == "__main__":
    main()

