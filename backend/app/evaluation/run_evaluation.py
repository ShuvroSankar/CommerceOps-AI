
import argparse
import json
import os
from pathlib import Path
from statistics import mean

import psycopg

from app.embeddings.model import embed_query
from app.retrieval.search import search_chunks
from app.evaluation.metrics import calculate_metrics


DEFAULT_DATASET = Path("/data/evaluation/retrieval_eval.json")
DEFAULT_OUTPUT = Path("/data/evaluation/retrieval_eval_report.json")


def load_dataset(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def evaluate(dataset: list[dict], k: int, threshold: float) -> dict:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is not set.")

    cases = []
    retrieval_metrics = []
    unsupported_cases = []

    with psycopg.connect(database_url) as connection:
        for case in dataset:
            question = case["question"]
            query_vector = embed_query(question)
            results = search_chunks(connection, query_vector, k)

            relevant_chunks = case["relevant_chunks"]
            metrics = None

            if relevant_chunks:
                metrics = calculate_metrics(results, relevant_chunks, k)
                retrieval_metrics.append(metrics)

            # Match the production RAG acceptance decision:
            # only the top-ranked result determines acceptance.
            top_score = results[0]["score"] if results else None
            top_result_accepted = (
                top_score is not None and top_score >= threshold
            )

            record = {
                "id": case["id"],
                "question": question,
                "category": case["category"],
                "answerable": case["answerable"],
                "retrieval_metrics": metrics,
                "top_results": results,
                "top_result_accepted": top_result_accepted,
            }
            cases.append(record)

            if case["category"] == "unsupported":
                unsupported_cases.append({
                    "id": case["id"],
                    "question": question,
                    "retrieved_results": len(results),
                    "top_result_accepted": top_result_accepted,
                    "false_positive": top_result_accepted,
                    "highest_score": top_score,
                })

    summary = {
        "evaluated_questions": len(cases),
        "questions_with_relevant_labels": len(retrieval_metrics),
        "k": k,
        "relevance_threshold": threshold,
        "retrieval_metrics": {
            "precision_at_k": round(
                mean(item["precision_at_k"] for item in retrieval_metrics), 4
            ) if retrieval_metrics else 0.0,
            "recall_at_k": round(
                mean(item["recall_at_k"] for item in retrieval_metrics), 4
            ) if retrieval_metrics else 0.0,
            "mrr": round(
                mean(item["reciprocal_rank"] for item in retrieval_metrics), 4
            ) if retrieval_metrics else 0.0,
        },
        "unsupported_question_results": {
            "total": len(unsupported_cases),
            "false_positives": sum(
                item["false_positive"] for item in unsupported_cases
            ),
            "cases": unsupported_cases,
        },
    }

    return {
        "summary": summary,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CommerceOps AI retrieval quality."
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--threshold",
        type=float,
        default=float(os.getenv("RAG_MIN_RELEVANCE_SCORE", "0.35")),
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")

    dataset = load_dataset(args.dataset)
    report = evaluate(dataset, args.k, args.threshold)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    summary = report["summary"]

    print("\n=== CommerceOps AI Retrieval Evaluation ===")
    print(f"Questions evaluated: {summary['evaluated_questions']}")
    print(f"K: {summary['k']}")
    print(f"Relevance threshold: {summary['relevance_threshold']}")

    print("\nRetrieval metrics:")
    for name, value in summary["retrieval_metrics"].items():
        print(f"  {name}: {value}")

    unsupported = summary["unsupported_question_results"]
    print("\nUnsupported-question checks:")
    print(f"  Total: {unsupported['total']}")
    print(f"  False positives: {unsupported['false_positives']}")

    for case in unsupported["cases"]:
        print(
            f"  {case['id']}: highest score={case['highest_score']}, "
            f"top result accepted={case['top_result_accepted']}"
        )

    print(f"\nDetailed report saved to: {args.output}")


if __name__ == "__main__":
    main()
