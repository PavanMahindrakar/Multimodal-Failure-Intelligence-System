"""
Train multimodal fusion models on FD001 using tabular features + LSTM embeddings.

Models:
- Tabular-only Logistic Regression (baseline)
- Fusion Logistic Regression
- Fusion MLP

Evaluation:
ROC-AUC, Precision, Recall, F1 (binary label)

Data alignment is performed on (engine_id, cycle) and splits are engine-level.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple
import json
import random

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score


# =========================
# Paths & constants
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAB_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_tabular.csv"
EMB_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_lstm_embeddings.csv"
OUT_PATH = PROJECT_ROOT / "evaluation" / "fd001_fusion_models.json"

VAL_RATIO = 0.2
SEED = 42
POS_LABEL = 1


# =========================
# Reproducibility
# =========================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# =========================
# Utilities
# =========================
def load_and_align() -> pd.DataFrame:
    tab = pd.read_csv(TAB_PATH)
    emb = pd.read_csv(EMB_PATH)

    required_tab = {"engine_id", "cycle", "label"}
    required_emb = {"engine_id", "cycle"}

    if not required_tab.issubset(tab.columns):
        raise ValueError(f"Tabular CSV missing columns: {required_tab - set(tab.columns)}")
    if not required_emb.issubset(emb.columns):
        raise ValueError(f"Embedding CSV missing columns: {required_emb - set(emb.columns)}")

    df = tab.merge(emb, on=["engine_id", "cycle"], how="inner")
    return df


def split_by_engine(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    engines = df["engine_id"].unique()
    train_eng, val_eng = train_test_split(
        engines, test_size=VAL_RATIO, random_state=SEED, shuffle=True
    )
    train_df = df[df["engine_id"].isin(train_eng)].reset_index(drop=True)
    val_df = df[df["engine_id"].isin(val_eng)].reset_index(drop=True)
    return train_df, val_df


def get_feature_sets(df: pd.DataFrame):
    tab_features = [c for c in df.columns if c not in {"engine_id", "cycle", "RUL", "label"} and not c.startswith("emb_")]
    emb_features = [c for c in df.columns if c.startswith("emb_")]
    fusion_features = tab_features + emb_features
    return tab_features, emb_features, fusion_features


def evaluate_model(model, X_val, y_val) -> Dict[str, float]:
    prob = model.predict_proba(X_val)[:, 1]
    pred = (prob >= 0.5).astype(int)

    return {
        "roc_auc": roc_auc_score(y_val, prob),
        "precision": precision_score(y_val, pred, zero_division=0),
        "recall": recall_score(y_val, pred, zero_division=0),
        "f1": f1_score(y_val, pred, zero_division=0),
    }


# =========================
# Main
# =========================
def main() -> None:
    set_seed(SEED)

    df = load_and_align()
    train_df, val_df = split_by_engine(df)

    tab_feats, emb_feats, fusion_feats = get_feature_sets(df)

    y_train = train_df["label"].to_numpy()
    y_val = val_df["label"].to_numpy()

    results = {}

    # -------------------------
    # Tabular-only baseline
    # -------------------------
    X_tr_tab = train_df[tab_feats].to_numpy(np.float32)
    X_va_tab = val_df[tab_feats].to_numpy(np.float32)

    tab_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]
    )
    tab_model.fit(X_tr_tab, y_train)
    results["tabular_logistic_regression"] = {
        **evaluate_model(tab_model, X_va_tab, y_val),
        "features": len(tab_feats),
    }

    # -------------------------
    # Fusion: Logistic Regression
    # -------------------------
    X_tr_fus = train_df[fusion_feats].to_numpy(np.float32)
    X_va_fus = val_df[fusion_feats].to_numpy(np.float32)

    fusion_lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)),
        ]
    )
    fusion_lr.fit(X_tr_fus, y_train)
    results["fusion_logistic_regression"] = {
        **evaluate_model(fusion_lr, X_va_fus, y_val),
        "features": len(fusion_feats),
    }

    # -------------------------
    # Fusion: MLP
    # -------------------------
    fusion_mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    max_iter=30,
                    random_state=SEED,
                ),
            ),
        ]
    )
    fusion_mlp.fit(X_tr_fus, y_train)
    results["fusion_mlp"] = {
        **evaluate_model(fusion_mlp, X_va_fus, y_val),
        "features": len(fusion_feats),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))

    print("Fusion model results:")
    for k, v in results.items():
        print(k, "->", v)
    print("Saved results to:", OUT_PATH.as_posix())


if __name__ == "__main__":
    main()
