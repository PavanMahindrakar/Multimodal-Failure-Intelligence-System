"""
FastAPI service for GenAI-based maintenance explanations
using fusion model outputs + RAG + local LLM.

Run:
  uvicorn genai_layer.api:app --reload
"""

from pathlib import Path
from typing import List, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from genai_layer.rag_explainer import generate_explanation


# ---------------- Paths ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRED_PATH = PROJECT_ROOT / "evaluation" / "fd001_fusion_predictions.csv"


# ---------------- Load predictions once ----------------
if not PRED_PATH.exists():
    raise FileNotFoundError(f"Missing predictions file: {PRED_PATH}")

PRED_DF = pd.read_csv(PRED_PATH)


# ---------------- FastAPI app ----------------


app = FastAPI(
    title="FD001 Predictive Maintenance GenAI API",
    description="Real-time maintenance explanations using ML + RAG + Local LLM",
    version="1.0.0",
)


# ---------------- Request / Response Schemas ----------------
class ExplainRequest(BaseModel):
    engine_id: int
    cycle: Optional[int] = None  # if None → use latest
    min_failure_probability: float = 0.0


class ExplainResponse(BaseModel):
    engine_id: int
    cycle: int
    risk_level: str
    failure_probability: float
    explanation: str
    key_factors: List[str]
    recommended_action: str


# ---------------- Helper ----------------
def get_engine_row(engine_id: int, cycle: Optional[int]):
    df = PRED_DF[PRED_DF["engine_id"] == engine_id]

    if df.empty:
        return None

    if cycle is None:
        return df.sort_values("cycle").iloc[-1]

    match = df[df["cycle"] == cycle]
    if match.empty:
        return None

    return match.iloc[0]


# ---------------- Endpoints ----------------
@app.get("/")
def root():
    return {"message": "FD001 GenAI API is running"}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/explain", response_model=ExplainResponse)
def explain_engine(req: ExplainRequest):
    row = get_engine_row(req.engine_id, req.cycle)

    if row is None:
        raise HTTPException(status_code=404, detail="Engine/cycle not found")

    failure_prob = float(row["predicted_failure_probability"])

    if failure_prob < req.min_failure_probability:
        raise HTTPException(
            status_code=400,
            detail="Failure probability below requested threshold",
        )

    key_factors = (
        str(row.get("top_contributing_features", "")).split(";")
        + [str(row.get("temporal_health_summary", ""))]
    )

    explanation = generate_explanation(
        engine_id=int(row["engine_id"]),
        cycle=int(row["cycle"]),
        failure_probability=failure_prob,
        key_factors=[k.strip() for k in key_factors if k.strip()],
        estimated_rul=row.get("estimated_rul"),
    )

    return explanation


@app.get("/explain/top-risk", response_model=List[ExplainResponse])
def explain_top_risk(
    k: int = 3,
    min_failure_probability: float = 0.5,
):
    df = (
        PRED_DF.sort_values("predicted_failure_probability", ascending=False)
        .groupby("engine_id", as_index=False)
        .tail(1)
    )

    df = df[df["predicted_failure_probability"] >= min_failure_probability]
    df = df.head(k)

    outputs = []

    for _, row in df.iterrows():
        key_factors = (
            str(row.get("top_contributing_features", "")).split(";")
            + [str(row.get("temporal_health_summary", ""))]
        )

        outputs.append(
            generate_explanation(
                engine_id=int(row["engine_id"]),
                cycle=int(row["cycle"]),
                failure_probability=float(row["predicted_failure_probability"]),
                key_factors=[k.strip() for k in key_factors if k.strip()],
                estimated_rul=row.get("estimated_rul"),
            )
        )

    return outputs
