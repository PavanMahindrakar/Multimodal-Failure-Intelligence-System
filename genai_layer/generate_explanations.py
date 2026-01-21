"""
GenAI Explanation Layer for FD001 Predictive Maintenance

This module converts multimodal model outputs into
human-readable maintenance explanations.

Design:
- Deterministic, auditable, JSON-only output
- No dependence on model internals
- Can be used with or without an external LLM
- Safe for industrial logging and review

You can later replace the rule-based text generator
with an LLM call (OpenAI, Azure, etc.) without changing
the output schema.
"""

from __future__ import annotations

from typing import Dict, List, Optional
import json


# =========================
# Risk thresholds (tunable)
# =========================
LOW_RISK_TH = 0.3
HIGH_RISK_TH = 0.7


# =========================
# Core explanation logic
# =========================
def risk_level_from_probability(p: float) -> str:
    if p >= HIGH_RISK_TH:
        return "HIGH"
    if p >= LOW_RISK_TH:
        return "MEDIUM"
    return "LOW"


def recommended_action_from_risk(risk: str) -> str:
    if risk == "HIGH":
        return "Perform maintenance soon and schedule an immediate inspection."
    if risk == "MEDIUM":
        return "Schedule an inspection and continue close monitoring."
    return "Continue monitoring under normal maintenance procedures."


def generate_explanation_text(
    risk: str,
    failure_probability: float,
    key_factors: List[str],
    temporal_health_summary: str,
    estimated_rul: Optional[float],
) -> str:
    base = []

    if risk == "HIGH":
        base.append(
            "The engine shows a high likelihood of imminent failure based on recent operating behavior."
        )
    elif risk == "MEDIUM":
        base.append(
            "The engine exhibits early signs of degradation that warrant attention, though immediate failure is not certain."
        )
    else:
        base.append(
            "The engine is operating within expected limits with no strong indications of imminent failure."
        )

    base.append(
        "This assessment is driven by observed sensor trends and the recent temporal health pattern."
    )

    if temporal_health_summary:
        base.append(f"Temporal analysis indicates {temporal_health_summary}.")

    if estimated_rul is not None:
        base.append(
            f"The estimated remaining useful life is approximately {int(estimated_rul)} cycles."
        )

    if key_factors:
        base.append(
            "Key contributing factors include: " + "; ".join(key_factors) + "."
        )

    base.append(
        "This explanation is intended to support maintenance decision-making and should be reviewed alongside operational context."
    )

    return " ".join(base)


# =========================
# Public API
# =========================
def generate_maintenance_explanation(
    engine_id: int,
    cycle: int,
    predicted_failure_probability: float,
    top_contributing_tabular_features: List[str],
    temporal_health_summary: str,
    estimated_remaining_useful_life: Optional[float] = None,
) -> Dict:
    """
    Generate a strict-JSON maintenance explanation for one engine-cycle.
    """

    risk = risk_level_from_probability(predicted_failure_probability)
    explanation = generate_explanation_text(
        risk=risk,
        failure_probability=predicted_failure_probability,
        key_factors=top_contributing_tabular_features,
        temporal_health_summary=temporal_health_summary,
        estimated_rul=estimated_remaining_useful_life,
    )

    output = {
        "engine_id": int(engine_id),
        "cycle": int(cycle),
        "risk_level": risk,
        "failure_probability": round(float(predicted_failure_probability), 4),
        "explanation": explanation,
        "key_factors": top_contributing_tabular_features,
        "recommended_action": recommended_action_from_risk(risk),
    }

    return output


# =========================
# Example usage (safe to remove)
# =========================
if __name__ == "__main__":
    example = generate_maintenance_explanation(
        engine_id=23,
        cycle=146,
        predicted_failure_probability=0.91,
        top_contributing_tabular_features=[
            "sensor_11 increasing abnormally",
            "sensor_4 deviation from baseline",
            "accelerating degradation trend",
        ],
        temporal_health_summary="an accelerating degradation trend over recent cycles",
        estimated_remaining_useful_life=18,
    )

    print(json.dumps(example, indent=2))
