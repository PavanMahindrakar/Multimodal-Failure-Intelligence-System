from pathlib import Path
import pickle
import faiss
import ollama
from sentence_transformers import SentenceTransformer
from typing import List, Optional, Dict


# ---------------- Paths ----------------
BASE_DIR = Path(__file__).parent
VECTOR_DIR = BASE_DIR / "vector_store"


# ---------------- Load Vector Store ----------------
index = faiss.read_index(str(VECTOR_DIR / "kb.index"))
with open(VECTOR_DIR / "docs.pkl", "rb") as f:
    DOCS = pickle.load(f)


# ---------------- Embedding Model ----------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_context(query: str, k: int = 2) -> str:
    """
    Retrieve top-k relevant maintenance knowledge snippets
    using cosine similarity over embeddings.
    """
    emb = embedder.encode([query], normalize_embeddings=True)
    _, idx = index.search(emb, k)
    return "\n".join(DOCS[i] for i in idx[0])


def generate_explanation(
    engine_id: int,
    cycle: int,
    failure_probability: float,
    key_factors: List[str],
    estimated_rul: Optional[float] = None,
) -> Dict:
    """
    Generate a human-readable maintenance explanation using RAG + local LLM.

    Rules enforced via prompt:
    - Describe observable trends only
    - Avoid inferring physical root causes
    - Use cautious, professional language
    """

    context = retrieve_context(" ".join(key_factors))

    prompt = f"""
You are a reliability engineering assistant.

STRICT RULES:
- Describe only observable trends explicitly provided.
- Do NOT infer physical root causes or internal component failures.
- Do NOT speculate beyond the given inputs.
- Use cautious, factual, professional language.
- If uncertainty exists, state it clearly.

Trusted maintenance reference:
{context}

Observed engine status:
- Engine ID: {engine_id}
- Cycle: {cycle}
- Predicted failure probability: {failure_probability:.2f}
- Estimated Remaining Useful Life (RUL): {estimated_rul if estimated_rul is not None else "unknown"}
- Observed factors: {", ".join(key_factors)}

Task:
Generate a concise maintenance explanation suitable for review
by reliability and operations engineers.
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": 0.15,   # low creativity, high determinism
            "top_p": 0.9,
        },
    )

    # Risk banding (explicit, deterministic)
    if failure_probability > 0.7:
        risk = "HIGH"
        action = "Perform maintenance soon"
    elif failure_probability > 0.3:
        risk = "MEDIUM"
        action = "Schedule inspection"
    else:
        risk = "LOW"
        action = "Continue monitoring"

    return {
        "engine_id": engine_id,
        "cycle": cycle,
        "risk_level": risk,
        "failure_probability": round(float(failure_probability), 4),
        "explanation": response["message"]["content"].strip(),
        "key_factors": key_factors,
        "recommended_action": action,
    }


# ---------------- Local Test ----------------
if __name__ == "__main__":
    result = generate_explanation(
        engine_id=1,
        cycle=120,
        failure_probability=0.82,
        key_factors=[
            "sensor_11 deviation from baseline",
            "sensor_4 sustained drift",
            "consistent degradation trend over recent cycles",
        ],
        estimated_rul=18,
    )

    import json
    print(json.dumps(result, indent=2))
