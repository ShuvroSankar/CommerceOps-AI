
from psycopg import Connection

from app.retrieval.keyword import search_chunks_keyword
from app.retrieval.search import search_chunks


def search_chunks_hybrid(
    connection: Connection,
    query_vector: list[float],
    query: str,
    k: int = 5,
    candidate_k: int | None = None,
    rrf_constant: int = 60,
    allowed_visibility: tuple[str, ...] = ('public',),
) -> list[dict]:
    """Combine semantic and keyword rankings using Reciprocal Rank Fusion."""

    if k < 1:
        raise ValueError("k must be at least 1.")

    if rrf_constant < 0:
        raise ValueError("rrf_constant must be non-negative.")

    if candidate_k is None:
        candidate_k = max(k * 2, k)

    if candidate_k < k:
        raise ValueError("candidate_k must be at least k.")

    if tuple(allowed_visibility) == ("public",):
        semantic_results = search_chunks(connection, query_vector, candidate_k)
        keyword_results = search_chunks_keyword(connection, query, candidate_k)
    else:
        semantic_results = search_chunks(connection, query_vector, candidate_k, allowed_visibility=allowed_visibility)
        keyword_results = search_chunks_keyword(connection, query, candidate_k, allowed_visibility=allowed_visibility)

    fused: dict[tuple[str, int], dict] = {}

    for rank, result in enumerate(semantic_results, start=1):
        key = (result["source"], result["chunk_index"])

        fused[key] = {
            **result,
            "semantic_rank": rank,
            "keyword_rank": None,
            "score": 1.0 / (rrf_constant + rank),
        }

    for rank, result in enumerate(keyword_results, start=1):
        key = (result["source"], result["chunk_index"])

        if key in fused:
            fused[key]["keyword_rank"] = rank
            fused[key]["score"] += 1.0 / (rrf_constant + rank)
        else:
            fused[key] = {
                **result,
                "semantic_rank": None,
                "keyword_rank": rank,
                "score": 1.0 / (rrf_constant + rank),
            }

    ranked_results = sorted(
        fused.values(),
        key=lambda item: (
            -item["score"],
            item["source"],
            item["chunk_index"],
        ),
    )

    for result in ranked_results:
        result["score"] = round(result["score"], 6)

    return ranked_results[:k]
