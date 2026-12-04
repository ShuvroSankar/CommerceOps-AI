def calculate_metrics(results: list[dict], relevant_chunks: list[dict], k: int) -> dict:
    """Calculate Precision@K, Recall@K, and MRR for one query."""

    relevant = {
        (item["source"], item["chunk_index"])
        for item in relevant_chunks
    }

    retrieved = [
        (item["source"], item["chunk_index"])
        for item in results[:k]
    ]

    hits = [item for item in retrieved if item in relevant]

    precision = len(hits) / k if k else 0.0
    recall = len(set(hits)) / len(relevant) if relevant else 0.0

    reciprocal_rank = 0.0
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            reciprocal_rank = 1.0 / rank
            break

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "reciprocal_rank": round(reciprocal_rank, 4),
        "relevant_chunks_found": len(set(hits)),
        "relevant_chunks_total": len(relevant),
    }
