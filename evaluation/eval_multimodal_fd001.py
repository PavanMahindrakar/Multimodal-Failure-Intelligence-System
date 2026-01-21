"""
Compare FD001 models across modalities:
1) Tabular-only (rolling stats)
2) Time-series-only (LSTM on sensor windows)
3) Text-only (TF-IDF + linear)
4) Multimodal fused (LSTM + tabular MLP + TF-IDF MLP)

Metrics: ROC-AUC, Precision, Recall, F1. Also plots comparison charts.

Notes:
- Uses engine-wise train/val split to avoid leakage.
- Text logs are synthetic rule-based (see generate_logs) to keep this example self-contained.
- Keep epochs small for the neural models to stay lightweight; tune as needed.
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from eda.load_fd001 import load_fd001
from feature_engineering.fd001_degradation_features import (
    RollingFeatureConfig,
    default_informative_sensors,
    make_degradation_features,
)
from dl_models.fd001_lstm_dataset import (
    WindowConfig,
    build_sliding_windows,
    default_selected_sensors,
    train_val_split_by_engine,
)
from dl_models.multimodal_fd001_model import (
    MultimodalFailureSoonClassifier,
    MultimodalModelConfig,
    build_tfidf_vectorizer,
    tfidf_transform_to_dense,
)


@dataclass(frozen=True)
class EvalConfig:
    data_path: Path = Path("data/raw")
    rul_threshold: int = 30
    tab_roll_window: int = 20
    ts_window: int = 30
    val_ratio: float = 0.2
    seed: int = 42
    batch_size: int = 64
    epochs_ts: int = 5
    epochs_mm: int = 8
    lr: float = 1e-3


# -------------------------------------------------
# Data prep helpers
# -------------------------------------------------
def add_rul_and_label(train_df: pd.DataFrame, rul_threshold: int) -> pd.DataFrame:
    df = train_df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    df["label"] = (df["RUL"] <= rul_threshold).astype(int)
    return df


def generate_logs(featured_df: pd.DataFrame, window: int) -> pd.Series:
    """
    Simple rule-based synthetic logs from rolling slopes:
    - vibration warning if sensor_4/7/9 slope positive
    - thermal anomaly if sensor_3/11 slope positive
    - maintenance required if any slope magnitude is large
    """
    vib = ["sensor_4", "sensor_7", "sensor_9"]
    temp = ["sensor_3", "sensor_11"]
    slope_cols = [c for c in featured_df.columns if c.endswith(f"__roll_slope_w{window}")]

    def row_log(row):
        msg = []
        for s in vib:
            c = f"{s}__roll_slope_w{window}"
            if c in row and row[c] > 0.02:
                msg.append("vibration warning")
                break
        for s in temp:
            c = f"{s}__roll_slope_w{window}"
            if c in row and row[c] > 0.02:
                msg.append("thermal anomaly")
                break
        max_slope = max(abs(row[c]) for c in slope_cols) if slope_cols else 0.0
        if max_slope > 0.05:
            msg.append("maintenance required")
        if not msg:
            msg.append("no issues; continue monitoring")
        return "; ".join(msg)

    return featured_df.apply(row_log, axis=1)


def build_tabular(cfg: EvalConfig):
    train_df, _, _ = load_fd001(cfg.data_path)
    train_df = add_rul_and_label(train_df, cfg.rul_threshold)
    sensors = default_informative_sensors()
    feat_cfg = RollingFeatureConfig(window=cfg.tab_roll_window, min_periods=1, center=False)
    featured = make_degradation_features(train_df, sensors=sensors, config=feat_cfg, keep_original=False)
    feature_cols = [c for c in featured.columns if "__roll_" in c]
    logs = generate_logs(featured, cfg.tab_roll_window)
    featured["log_text"] = logs
    return featured, feature_cols


def build_time_series(cfg: EvalConfig, df_labeled: pd.DataFrame):
    sensors = default_selected_sensors()
    ts_cfg = WindowConfig(window_size=cfg.ts_window, stride=1, min_cycles=cfg.ts_window)
    X, y = build_sliding_windows(df_labeled, sensors=sensors, target_col="label", config=ts_cfg)
    return X, y, sensors


def vectorize_logs(texts: pd.Series):
    vec = build_tfidf_vectorizer(max_features=4000, ngram_range=(1, 2), min_df=2)
    vec.fit(texts)
    X = tfidf_transform_to_dense(vec, texts)
    return vec, X


# -------------------------------------------------
# Metrics / plotting
# -------------------------------------------------
def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    return dict(
        roc_auc=float(roc_auc_score(y_true, y_prob)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
    )


def plot_comparison(metrics: Dict[str, Dict[str, float]], out_path: Path):
    """Bar plots for ROC-AUC and F1 across models."""
    sns.set_theme(style="whitegrid")
    rows = []
    for name, m in metrics.items():
        rows.append({"model": name, "metric": "roc_auc", "value": m["roc_auc"]})
        rows.append({"model": name, "metric": "f1", "value": m["f1"]})
    df = pd.DataFrame(rows)
    plt.figure(figsize=(8, 4))
    sns.barplot(data=df, x="model", y="value", hue="metric")
    plt.ylim(0, 1.0)
    plt.title("FD001 validation performance (higher is better)")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    plt.close()


# -------------------------------------------------
# Training helpers for neural models
# -------------------------------------------------
def train_simple_nn(model, loader, val_loader, epochs, lr, device):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = [t.to(device) if isinstance(t, torch.Tensor) else t for t in (xb if isinstance(xb, (list, tuple)) else [xb])]
            yb = yb.to(device).float()
            opt.zero_grad()
            logits = model(*xb) if isinstance(xb, (list, tuple)) else model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    probs = []
    ys = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = [t.to(device) if isinstance(t, torch.Tensor) else t for t in (xb if isinstance(xb, (list, tuple)) else [xb])]
            logits = model(*xb) if isinstance(xb, (list, tuple)) else model(xb)
            prob = torch.sigmoid(logits).cpu().numpy()
            probs.append(prob)
            ys.append(yb.numpy())
    return np.concatenate(ys), np.concatenate(probs).ravel()


# -------------------------------------------------
# Main evaluation
# -------------------------------------------------
def main():
    cfg = EvalConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tabular features + logs
    tab_df, feature_cols = build_tabular(cfg)

    # Engine-wise split
    train_ids, val_ids = train_val_split_by_engine(tab_df, val_ratio=cfg.val_ratio, seed=cfg.seed)
    tab_train = tab_df[tab_df["engine_id"].isin(train_ids)].copy()
    tab_val = tab_df[tab_df["engine_id"].isin(val_ids)].copy()

    # Text vectorization (fit on train logs)
    vec, X_text_train = vectorize_logs(tab_train["log_text"])
    X_text_val = tfidf_transform_to_dense(vec, tab_val["log_text"])

    # Tabular-only model (LogReg)
    X_tab_train = tab_train[feature_cols].to_numpy(dtype=np.float32)
    y_tab_train = tab_train["label"].to_numpy()
    X_tab_val = tab_val[feature_cols].to_numpy(dtype=np.float32)
    y_tab_val = tab_val["label"].to_numpy()

    clf_tab = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf_tab.fit(X_tab_train, y_tab_train)
    prob_tab = clf_tab.predict_proba(X_tab_val)[:, 1]
    metrics_tab = compute_metrics(y_tab_val, prob_tab)

    # Text-only model (LogReg)
    clf_txt = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf_txt.fit(X_text_train, y_tab_train)  # same targets
    prob_txt = clf_txt.predict_proba(X_text_val)[:, 1]
    metrics_txt = compute_metrics(y_tab_val, prob_txt)

    # Time-series-only model (LSTM)
    df_labeled = tab_df[["engine_id", "cycle", "label"] + default_selected_sensors()].copy()
    X_ts, y_ts, sensors_ts = build_time_series(cfg, df_labeled)
    # Align splits by engine_id membership
    ts_mask_train = np.isin(
        df_labeled.sort_values(["engine_id", "cycle"]).groupby("engine_id").head(1)["engine_id"].unique(),
        train_ids,
    )
    # Simpler: split windows by engine_id contained in train_ids/val_ids
    eng_cycle = df_labeled.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    # Map engine_id per window by reconstructing during generation is complex; use mask from original group
    engine_ids_ts = []
    for eng_id, g in df_labeled.groupby("engine_id", sort=False):
        if len(g) < cfg.ts_window:
            continue
        engine_ids_ts.extend([eng_id] * (len(g) - cfg.ts_window + 1))
    engine_ids_ts = np.array(engine_ids_ts)
    tr_idx = np.isin(engine_ids_ts, train_ids)
    va_idx = np.isin(engine_ids_ts, val_ids)

    X_ts_tr, y_ts_tr = X_ts[tr_idx], y_ts[tr_idx]
    X_ts_va, y_ts_va = X_ts[va_idx], y_ts[va_idx]

    ds_tr = TensorDataset(torch.from_numpy(X_ts_tr), torch.from_numpy(y_ts_tr))
    ds_va = TensorDataset(torch.from_numpy(X_ts_va), torch.from_numpy(y_ts_va))
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=cfg.batch_size, shuffle=False)

    class LSTMHead(nn.Module):
        def __init__(self, input_size, hidden=128):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden, num_layers=2, batch_first=True, dropout=0.1)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x):
            _, (h, _) = self.lstm(x)
            z = h[-1]
            return self.head(z).squeeze(1)

    model_ts = LSTMHead(input_size=len(sensors_ts))
    y_ts_val, prob_ts = train_simple_nn(model_ts, dl_tr, dl_va, cfg.epochs_ts, cfg.lr, device)
    metrics_ts = compute_metrics(y_ts_val, prob_ts)

    # Multimodal fused model: align windows with tabular rows at same engine_id+cycle end
    # For simplicity, align by taking tabular rows corresponding to cycles >= ts_window and build windows in the same order.
    # Rebuild windows keeping engine_id for alignment
    engine_ids_ordered = []
    X_ts_full_list = []
    y_ts_full_list = []
    df_sorted = df_labeled.sort_values(["engine_id", "cycle"])
    for eng_id, g in df_sorted.groupby("engine_id", sort=False):
        g = g.sort_values("cycle")
        if len(g) < cfg.ts_window:
            continue
        x = g[sensors_ts].to_numpy(dtype=np.float32)
        y = g["label"].to_numpy()
        cycles = g["cycle"].to_numpy()
        for end in range(cfg.ts_window - 1, len(g)):
            start = end - cfg.ts_window + 1
            X_ts_full_list.append(x[start : end + 1])
            y_ts_full_list.append(y[end])
            engine_ids_ordered.append((eng_id, cycles[end]))
    X_ts_full = np.stack(X_ts_full_list).astype(np.float32)
    y_ts_full = np.array(y_ts_full_list)

    # Build lookup for tabular/text by (engine_id, cycle)
    tab_lookup = tab_df.set_index(["engine_id", "cycle"])
    tab_features = []
    tab_texts = []
    keep_mask = []
    for (eng_id, cyc) in engine_ids_ordered:
        if (eng_id, cyc) in tab_lookup.index:
            row = tab_lookup.loc[(eng_id, cyc)]
            tab_features.append(row[feature_cols].to_numpy(dtype=np.float32))
            tab_texts.append(row["log_text"])
            keep_mask.append(True)
        else:
            keep_mask.append(False)
    keep_mask = np.array(keep_mask)
    X_ts_full = X_ts_full[keep_mask]
    y_ts_full = y_ts_full[keep_mask]
    tab_features = np.stack(tab_features)
    tab_texts = pd.Series(tab_texts)

    # Vectorize text for kept rows
    vec_mm, X_txt_full = vectorize_logs(tab_texts)

    # Split by engine_id
    eng_ids_mm = np.array([eid for (eid, _) in np.array(engine_ids_ordered)[keep_mask]])
    tr_mask = np.isin(eng_ids_mm, train_ids)
    va_mask = np.isin(eng_ids_mm, val_ids)

    X_ts_tr_mm, X_tab_tr_mm, X_txt_tr_mm, y_tr_mm = (
        X_ts_full[tr_mask],
        tab_features[tr_mask],
        X_txt_full[tr_mask],
        y_ts_full[tr_mask],
    )
    X_ts_va_mm, X_tab_va_mm, X_txt_va_mm, y_va_mm = (
        X_ts_full[va_mask],
        tab_features[va_mask],
        X_txt_full[va_mask],
        y_ts_full[va_mask],
    )

    ds_tr_mm = TensorDataset(
        torch.from_numpy(X_ts_tr_mm),
        torch.from_numpy(X_tab_tr_mm),
        torch.from_numpy(X_txt_tr_mm),
        torch.from_numpy(y_tr_mm),
    )
    ds_va_mm = TensorDataset(
        torch.from_numpy(X_ts_va_mm),
        torch.from_numpy(X_tab_va_mm),
        torch.from_numpy(X_txt_va_mm),
        torch.from_numpy(y_va_mm),
    )

    dl_tr_mm = DataLoader(ds_tr_mm, batch_size=cfg.batch_size, shuffle=True)
    dl_va_mm = DataLoader(ds_va_mm, batch_size=cfg.batch_size, shuffle=False)

    class MMWrapper(nn.Module):
        def __init__(self, ts_dim, tab_dim, txt_dim):
            super().__init__()
            self.model = MultimodalFailureSoonClassifier(
                ts_input_size=ts_dim,
                tab_input_dim=tab_dim,
                text_input_dim=txt_dim,
                cfg=MultimodalModelConfig(),
            )

        def forward(self, x_ts, x_tab, x_txt):
            return self.model(x_ts, x_tab, x_txt)

    model_mm = MMWrapper(ts_dim=len(sensors_ts), tab_dim=tab_features.shape[1], txt_dim=X_txt_full.shape[1])

    # Custom train loop for multimodal
    def train_mm(model, dl_tr, dl_va, epochs, lr, device):
        model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            model.train()
            for x_ts_b, x_tab_b, x_txt_b, y_b in dl_tr:
                x_ts_b = x_ts_b.to(device).float()
                x_tab_b = x_tab_b.to(device).float()
                x_txt_b = x_txt_b.to(device).float()
                y_b = y_b.to(device).float()
                opt.zero_grad()
                logits = model(x_ts_b, x_tab_b, x_txt_b).squeeze(1)
                loss = loss_fn(logits, y_b)
                loss.backward()
                opt.step()
        model.eval()
        all_probs, all_y = [], []
        with torch.no_grad():
            for x_ts_b, x_tab_b, x_txt_b, y_b in dl_va:
                x_ts_b = x_ts_b.to(device).float()
                x_tab_b = x_tab_b.to(device).float()
                x_txt_b = x_txt_b.to(device).float()
                logits = model(x_ts_b, x_tab_b, x_txt_b).squeeze(1)
                probs = torch.sigmoid(logits).cpu().numpy()
                all_probs.append(probs)
                all_y.append(y_b.numpy())
        return np.concatenate(all_y), np.concatenate(all_probs)

    y_mm_val, prob_mm = train_mm(model_mm, dl_tr_mm, dl_va_mm, cfg.epochs_mm, cfg.lr, device)
    metrics_mm = compute_metrics(y_mm_val, prob_mm)

    # Collect metrics
    all_metrics = {
        "tabular": metrics_tab,
        "text": metrics_txt,
        "time_series": metrics_ts,
        "multimodal": metrics_mm,
    }

    # Save metrics
    out_metrics_path = Path("evaluation") / "fd001_multimodal_comparison.json"
    out_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with out_metrics_path.open("w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, sort_keys=True)

    # Plot comparison
    plot_path = Path("report") / "fd001_multimodal_comparison.png"
    plot_comparison(all_metrics, plot_path)

    print("Saved metrics to:", out_metrics_path.as_posix())
    print("Saved comparison plot to:", plot_path.as_posix())
    print("Metrics:", all_metrics)


if __name__ == "__main__":
    main()
