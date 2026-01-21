"""
Extract fixed-length LSTM embeddings from the trained FD001 RUL regression model.

Requirements implemented:
1. Load the trained LSTM RUL regression model checkpoint.
2. Use the final hidden state as a sequence embedding.
3. Generate embeddings for all training windows.
4. Save embeddings with engine_id and cycle alignment (window end cycle).
5. Store results in data/processed/train_fd001_lstm_embeddings.csv.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEQ_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_processed.csv"
CKPT_PATH = PROJECT_ROOT / "evaluation" / "fd001_lstm_rul_regression.pt"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_lstm_embeddings.csv"

BATCH_SIZE = 256


def load_sequence_data() -> pd.DataFrame:
    df = pd.read_csv(SEQ_PATH)
    required = {"engine_id", "cycle", "RUL"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in processed train: {missing}")
    return df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def normalize_per_engine(df: pd.DataFrame, sensors: List[str]) -> pd.DataFrame:
    """Per-engine z-score normalization for selected sensors."""
    out = df.copy()
    eps = 1e-8
    g = out.groupby("engine_id", sort=False)
    for s in sensors:
        mu = g[s].transform("mean")
        sd = g[s].transform("std").replace(0, np.nan)
        out[s] = ((out[s] - mu) / (sd + eps)).fillna(0.0)
    return out


def build_windows_with_meta(
    df: pd.DataFrame,
    sensors: List[str],
    window_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build windows for ALL engines and return alignment metadata.

    Returns
    -------
    X: (N, T, F)
    engine_id_end: (N,)
    cycle_end: (N,)
    """
    X_list: List[np.ndarray] = []
    eng_list: List[int] = []
    cyc_list: List[int] = []

    for eng_id, g in df.groupby("engine_id", sort=False):
        g = g.sort_values("cycle")
        if len(g) < window_size:
            continue
        x = g[sensors].to_numpy(dtype=np.float32)
        cycles = g["cycle"].to_numpy(dtype=np.int64)
        for end in range(window_size - 1, len(g)):
            start = end - window_size + 1
            X_list.append(x[start : end + 1])
            eng_list.append(int(eng_id))
            cyc_list.append(int(cycles[end]))

    if not X_list:
        raise ValueError("No windows created; check window_size and input data.")

    X = np.stack(X_list).astype(np.float32)
    return X, np.array(eng_list, dtype=np.int64), np.array(cyc_list, dtype=np.int64)


class LSTMRULRegressor(nn.Module):
    """Same architecture used during training; exposes final hidden state embedding."""

    def __init__(self, input_size: int, hidden_size: int = 128, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        z = h[-1]
        return self.head(z).squeeze(1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return final hidden state embedding (B, hidden_size)."""
        _, (h, _) = self.lstm(x)
        return h[-1]


def main() -> None:
    if not CKPT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CKPT_PATH.as_posix()}\n"
            f"Run: python dl_models/train_lstm_rul_regression.py (it will save the checkpoint)."
        )

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    sensors = ckpt.get("sensors")
    window_size = int(ckpt.get("window_size", 30))
    input_size = int(ckpt.get("input_size", len(sensors) if sensors else 0))
    hidden_size = int(ckpt.get("hidden_size", 128))
    num_layers = int(ckpt.get("num_layers", 2))
    dropout = float(ckpt.get("dropout", 0.1))

    if not sensors:
        raise ValueError("Checkpoint is missing 'sensors' metadata.")

    df = load_sequence_data()
    missing_sensors = [s for s in sensors if s not in df.columns]
    if missing_sensors:
        raise ValueError(f"Processed CSV is missing sensors required by checkpoint: {missing_sensors}")

    df = normalize_per_engine(df, sensors)

    X, eng_ids, cyc_ends = build_windows_with_meta(df, sensors, window_size)

    model = LSTMRULRegressor(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    loader = DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=BATCH_SIZE, shuffle=False)

    embs = []
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device).float()
            z = model.encode(xb).cpu().numpy()
            embs.append(z)
    Z = np.concatenate(embs, axis=0)  # (N, H)

    meta_df = pd.DataFrame({
        "engine_id": eng_ids,
        "cycle": cyc_ends,
    })
    emb_df = pd.DataFrame(
        Z,
        columns=[f"emb_{i}" for i in range(Z.shape[1])]
    )
    out_df = pd.concat([meta_df, emb_df], axis=1)

    # out_df = pd.DataFrame(
        # {
            # "engine_id": eng_ids,
            # "cycle": cyc_ends,
        # }
    # )
    # for i in range(Z.shape[1]):
        # out_df[f"emb_{i}"] = Z[:, i]

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)

    print("Embeddings saved to:", OUT_PATH.as_posix())
    print("Embeddings shape:", out_df.shape)


if __name__ == "__main__":
    main()

