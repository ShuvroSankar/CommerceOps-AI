import os
from functools import lru_cache

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

# Must match VECTOR(n) in backend/database/init.sql.
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def get_model():
    """Load the model once per process (imported lazily: torch is heavy)."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Return L2-normalized embeddings, so cosine distance is well behaved."""
    vectors = get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    result = vectors.tolist()

    if result and len(result[0]) != EMBEDDING_DIM:
        raise ValueError(
            f"Model {MODEL_NAME} produces {len(result[0])}-dimensional "
            f"vectors, but the database column is VECTOR({EMBEDDING_DIM})."
        )

    return result


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def to_vector_literal(vector: list[float]) -> str:
    """Format a vector as a pgvector literal, e.g. '[0.1,0.2]'."""
    return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"
