from pathlib import Path
import pickle
import faiss
from sentence_transformers import SentenceTransformer


# Directories
BASE_DIR = Path(__file__).parent
KB_DIR = BASE_DIR / "knowledge_base"
VECTOR_DIR = BASE_DIR / "vector_store"

VECTOR_DIR.mkdir(exist_ok=True)


def main():
    documents = []

    for file in KB_DIR.glob("*.txt"):
        documents.append(file.read_text())

    if not documents:
        raise RuntimeError("No knowledge base documents found in knowledge_base/")

    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = embedder.encode(documents, normalize_embeddings=True)

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    faiss.write_index(index, str(VECTOR_DIR / "kb.index"))

    with open(VECTOR_DIR / "docs.pkl", "wb") as f:
        pickle.dump(documents, f)

    print("Vector store built successfully.")
    print(f"Documents indexed: {len(documents)}")
    print(f"Saved to: {VECTOR_DIR}")


if __name__ == "__main__":
    main()
