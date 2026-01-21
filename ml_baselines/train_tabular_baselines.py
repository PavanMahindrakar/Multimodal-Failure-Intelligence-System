"""
Train tabular baselines on FD001 degradation features.

Steps:
1. Load data/processed/train_fd001_tabular.csv.
2. Split data by engine_id into train/validation (no row-wise leakage).
3. Train:
   - Logistic Regression (with class weights)
   - Random Forest
4. Evaluate: ROC-AUC, Precision, Recall, F1.
5. Plot confusion matrices.
6. Print and save evaluation metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_tabular.csv"
EVAL_DIR = PROJECT_ROOT / "evaluation"
REPORT_DIR = PROJECT_ROOT / "report"

VAL_RATIO = 0.2
SEED = 42


def load_tabular() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    required = {"engine_id", "cycle", "RUL", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in tabular data: {missing}")
    return df


def train_val_split_by_engine(df: pd.DataFrame, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Engine-wise split to avoid leakage."""
    engine_ids = np.array(sorted(df["engine_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)
    n_val = int(np.ceil(len(engine_ids) * val_ratio))
    val_ids = engine_ids[:n_val]
    train_ids = engine_ids[n_val:]
    return train_ids, val_ids


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute ROC-AUC, Precision, Recall, F1 at given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "threshold": float(threshold),
    }


def plot_confusion(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, title: str, out_path: Path) -> None:
    """Plot confusion matrix and save."""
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


def main() -> None:
    df = load_tabular()

    feature_cols = [c for c in df.columns if c not in {"engine_id", "cycle", "RUL", "label"}]
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy(dtype=np.int64)

    train_ids, val_ids = train_val_split_by_engine(df, VAL_RATIO, SEED)
    tr_mask = df["engine_id"].isin(train_ids).to_numpy()
    va_mask = df["engine_id"].isin(val_ids).to_numpy()

    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_va, y_va = X[va_mask], y[va_mask]

    # Logistic Regression (with scaling)
    logreg = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )
    logreg.fit(X_tr, y_tr)
    prob_lr = logreg.predict_proba(X_va)[:, 1]
    metrics_lr = compute_metrics(y_va, prob_lr, threshold=0.5)
    metrics_lr.update({"model": "logistic_regression", "features": len(feature_cols), "val_ratio": VAL_RATIO, "seed": SEED})

    # Random Forest
    rf = RandomForestClassifier(
        n_estimators=400,
        random_state=SEED,
        n_jobs=-1,
        class_weight="balanced_subsample",
        max_depth=None,
        min_samples_leaf=1,
    )
    rf.fit(X_tr, y_tr)
    prob_rf = rf.predict_proba(X_va)[:, 1]
    metrics_rf = compute_metrics(y_va, prob_rf, threshold=0.5)
    metrics_rf.update({"model": "random_forest", "features": len(feature_cols), "val_ratio": VAL_RATIO, "seed": SEED, "n_estimators": 400})

    # Save metrics
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {"logistic_regression": metrics_lr, "random_forest": metrics_rf}
    out_metrics = EVAL_DIR / "fd001_tabular_baselines.json"
    with out_metrics.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)

    # Confusion matrices
    cm_lr_path = REPORT_DIR / "fd001_tabular_logreg_confusion.png"
    cm_rf_path = REPORT_DIR / "fd001_tabular_rf_confusion.png"
    plot_confusion(y_va, prob_lr, threshold=metrics_lr["threshold"], title="Logistic Regression (val)", out_path=cm_lr_path)
    plot_confusion(y_va, prob_rf, threshold=metrics_rf["threshold"], title="Random Forest (val)", out_path=cm_rf_path)

    # Print metrics
    print("Logistic Regression metrics:", metrics_lr)
    print("Random Forest metrics:", metrics_rf)
    print("Saved metrics to:", out_metrics.as_posix())
    print("Saved confusion matrices to:")
    print("-", cm_lr_path.as_posix())
    print("-", cm_rf_path.as_posix())


if __name__ == "__main__":
    main()

