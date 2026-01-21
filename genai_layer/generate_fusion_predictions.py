"""
Generate validation predictions from the trained fusion model
and save them for GenAI batch explanations.
"""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# =========================
# Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
TAB_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_tabular.csv"
EMB_PATH = PROJECT_ROOT / "data" / "processed" / "train_fd001_lstm_embeddings.csv"
OUT_PATH = PROJECT_ROOT / "evaluation" / "fd001_fusion_predictions.csv"

VAL_RATIO = 0.2
SEED = 42

# =========================
# Load + align
# =========================
tab = pd.read_csv(TAB_PATH)
emb = pd.read_csv(EMB_PATH)

df = tab.merge(emb, on=["engine_id", "cycle"], how="inner")

# Feature sets
tab_feats = [
    c for c in tab.columns
    if c not in {"engine_id", "cycle", "RUL", "label"}
]
emb_feats = [c for c in emb.columns if c.startswith("emb_")]
fusion_feats = tab_feats + emb_feats

# =========================
# Engine-level split
# =========================
engines = df["engine_id"].unique()
train_eng, val_eng = train_test_split(
    engines, test_size=VAL_RATIO, random_state=SEED, shuffle=True
)

train_df = df[df["engine_id"].isin(train_eng)]
val_df = df[df["engine_id"].isin(val_eng)]

X_train = train_df[fusion_feats].to_numpy(np.float32)
y_train = train_df["label"].to_numpy()
X_val = val_df[fusion_feats].to_numpy(np.float32)

# =========================
# Train fusion model
# =========================
model = Pipeline(
    [
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
        )),
    ]
)

model.fit(X_train, y_train)

# =========================
# Predict validation set
# =========================
val_probs = model.predict_proba(X_val)[:, 1]

out_df = val_df[["engine_id", "cycle"]].copy()
out_df["predicted_failure_probability"] = val_probs

# Simple placeholder summaries (can be refined later)
out_df["temporal_health_summary"] = "degradation trend inferred from recent operating history"
out_df["top_contributing_features"] = (
    "sensor_11 deviation; sensor_4 drift; temporal degradation pattern"
)

OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
out_df.to_csv(OUT_PATH, index=False)

print("Saved fusion predictions to:", OUT_PATH.as_posix())
print("Rows:", len(out_df))
