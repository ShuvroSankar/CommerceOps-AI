
import os
from functools import lru_cache

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

EMBEDDING_BACKEND = os.getenv(
    "EMBEDDING_BACKEND",
    "sentence-transformers",
).strip().lower()

# Must match VECTOR(n) in backend/database/init.sql.
EMBEDDING_DIM = 384


def _validate_backend() -> str:
    if EMBEDDING_BACKEND not in {"sentence-transformers", "onnx"}:
        raise ValueError(
            "EMBEDDING_BACKEND must be 'sentence-transformers' or 'onnx'."
        )
    return EMBEDDING_BACKEND


@lru_cache(maxsize=1)
def get_model():
    """Load the Sentence Transformers model lazily."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def _embed_sentence_transformers(
    texts: list[str],
    batch_size: int,
) -> list[list[float]]:
    vectors = get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return vectors.tolist()


def _embed_onnx(
    texts: list[str],
    batch_size: int,
) -> list[list[float]]:
    from app.embeddings.onnx_model import embed_texts as onnx_embed_texts

    return onnx_embed_texts(texts, batch_size=batch_size)


def embed_texts(
    texts: list[str],
    batch_size: int = 32,
) -> list[list[float]]:
    """Return normalized embeddings using the configured backend."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")

    backend = _validate_backend()

    if not texts:
        return []

    if backend == "onnx":
        result = _embed_onnx(texts, batch_size)
    else:
        result = _embed_sentence_transformers(texts, batch_size)

    for vector in result:
        if len(vector) != EMBEDDING_DIM:
            raise ValueError(
                f"Expected {EMBEDDING_DIM}-dimensional embeddings, "
                f"received {len(vector)}."
            )

    return result


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def to_vector_literal(vector: list[float]) -> str:
    """Format a vector as a pgvector literal."""
    return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"
