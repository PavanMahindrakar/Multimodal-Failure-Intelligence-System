"""
Batch-generate GenAI maintenance explanations using RAG + local LLM.

Optimized for:
- Latest cycle per engine
- High-risk engines only
- Top-K engines (demo / debugging )
"""

import json
import pandas as pd
from pathlib import Path

from genai_layer.rag_explainer import generate_explanation


# ---------------- Paths ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = PROJECT_ROOT / "evaluation" / "fd001_fusion_predictions.csv"
OUT_PATH = PROJECT_ROOT / "evaluation" / "fd001_genai_explanations.json"

# ---------------- Config ----------------
RISK_THRESHOLD = 0.30   # skip low-risk engines
TOP_K = 3             # change to 3 if needed


def main():
    df = pd.read_csv(PRED_PATH)

    # Keep only latest cycle per engine
    df = df.sort_values(["engine_id", "cycle"])
    df_latest = df.groupby("engine_id", as_index=False).tail(1)

    # Filter low-risk engines
    df_latest = df_latest[
        df_latest["predicted_failure_probability"] >= RISK_THRESHOLD
    ]

    # Keep only top-K highest risk engines
    df_latest = (
        df_latest
        .sort_values("predicted_failure_probability", ascending=False)
        .head(TOP_K)
        .reset_index(drop=True)
    )

    print(f"Generating explanations for {len(df_latest)} engines")

    outputs = []

    for idx, row in df_latest.iterrows():
        explanation = generate_explanation(
            engine_id=int(row["engine_id"]),
            cycle=int(row["cycle"]),
            failure_probability=float(row["predicted_failure_probability"]),
            key_factors=(
                str(row.get("top_contributing_features", "")).split(";")
                + [str(row.get("temporal_health_summary", ""))]
            ),
            estimated_rul=row.get("estimated_rul"),
        )

        outputs.append(explanation)
        print(f"Processed {idx + 1}/{len(df_latest)}")

    # Save explanations
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2)

    print("\nSaved GenAI explanations to:")
    print(OUT_PATH)


if __name__ == "__main__":
    main()
