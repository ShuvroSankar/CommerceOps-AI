import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import psycopg

from app.embeddings.model import embed_query
from app.retrieval.search import search_chunks


DEFAULT_DATASET = Path("/data/generalization/benchmark/questions.json")
DEFAULT_OUTPUT = Path(
    "/data/generalization/benchmark/retrieval_frozen_k5.json"
)

EXPECTED_CATEGORIES = {
    "supported",
    "partially_supported",
    "unsupported",
}


def load_and_validate_dataset(path: Path) -> list[dict]:
    raw = path.read_bytes()
    dataset = json.loads(raw)

    if not isinstance(dataset, list):
        raise ValueError("Benchmark must be a JSON list.")

    if len(dataset) != 60:
        raise ValueError(
            f"Expected 60 questions, found {len(dataset)}."
        )

    ids = [item["id"] for item in dataset]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate question IDs found.")

    counts = Counter(item["category"] for item in dataset)

    if set(counts) != EXPECTED_CATEGORIES:
        raise ValueError(f"Unexpected categories: {dict(counts)}")

    if any(counts[category] != 20 for category in EXPECTED_CATEGORIES):
        raise ValueError(
            f"Expected 20 questions per category: {dict(counts)}"
        )

    for item in dataset:
        if not item.get("question"):
            raise ValueError(f"Empty question: {item['id']}")

        expected_answerable = item["category"] == "supported"

        if item.get("answerable") is not expected_answerable:
            raise ValueError(
                f"Answerability mismatch for {item['id']}."
            )

    return dataset, hashlib.sha256(raw).hexdigest()


def build_retrieval_artifact(
    dataset: list[dict],
    dataset_hash: str,
    database_url: str,
    k: int,
) -> dict:
    cases = []

    with psycopg.connect(database_url) as connection:
        database_name = connection.execute(
            "SELECT current_database()"
        ).fetchone()[0]

        if database_name != "commerceops_generalization":
            raise RuntimeError(
                "Wrong database! Expected commerceops_generalization, "
                f"connected to {database_name}."
            )

        for index, item in enumerate(dataset, start=1):
            query_vector = embed_query(item["question"])
            results = search_chunks(connection, query_vector, k)

            cases.append({
                "id": item["id"],
                "question": item["question"],
                "category": item["category"],
                "answerable": item["answerable"],
                "expected_verdict": {
                    "supported": "sufficient",
                    "partially_supported": "partial",
                    "unsupported": "insufficient",
                }[item["category"]],
                "retrieved_results": len(results),
                "retrieved_context": results,
            })

            print(
                f"[{index:02d}/60] {item['id']}: "
                f"{len(results)} chunks retrieved"
            )

    return {
        "metadata": {
            "experiment": "Morrow Market independent generalization",
            "database": database_name,
            "retrieval_method": "semantic_cosine_similarity",
            "retrieval_function": "search_chunks",
            "top_k": k,
            "dataset": str(DEFAULT_DATASET),
            "dataset_sha256": dataset_hash,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "question_count": len(dataset),
            "category_counts": dict(
                Counter(item["category"] for item in dataset)
            ),
            "shared_context_protocol": (
                "The exact retrieved_context records in this artifact "
                "must be reused by both evidence-assessment architectures."
            ),
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build frozen retrieval context for the "
                    "Morrow Market generalization benchmark."
    )

    parser.add_argument(
        "--database-url",
        required=True,
        help="Explicit URL for commerceops_generalization.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k", type=int, default=5)

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")

    if args.output.exists():
        raise FileExistsError(
            f"Refusing to overwrite frozen artifact: {args.output}"
        )

    dataset, dataset_hash = load_and_validate_dataset(args.dataset)

    print(f"Questions: {len(dataset)}")
    print(f"Dataset SHA-256: {dataset_hash}")
    print(f"Top-k: {args.k}")
    print("Database: commerceops_generalization")
    print()

    artifact = build_retrieval_artifact(
        dataset=dataset,
        dataset_hash=dataset_hash,
        database_url=args.database_url,
        k=args.k,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as file:
        json.dump(artifact, file, indent=2, ensure_ascii=False)

    print()
    print("Retrieval artifact created successfully.")
    print(f"Questions processed: {len(artifact['cases'])}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
