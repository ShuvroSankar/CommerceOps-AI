
import argparse
import json
import os

from pathlib import Path
from statistics import mean

import psycopg

from app.embeddings.model import embed_query
from app.retrieval.search import search_chunks
from app.retrieval.hybrid import search_chunks_hybrid
from app.evaluation.metrics import calculate_metrics


DEFAULT_DATASET = Path("/data/evaluation/retrieval_eval.json")
DEFAULT_OUTPUT = Path("/data/evaluation/retrieval_comparison_report.json")


def load_dataset(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def summarize_metrics(metrics: list[dict]) -> dict:
    if not metrics:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
        }

    return {
        "precision_at_k": round(
            mean(item["precision_at_k"] for item in metrics), 4
        ),
        "recall_at_k": round(
            mean(item["recall_at_k"] for item in metrics), 4
        ),
        "mrr": round(
            mean(item["reciprocal_rank"] for item in metrics), 4
        ),
    }


def evaluate(
    dataset: list[dict],
    k: int,
    candidate_k: int,
) -> dict:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is not set.")

    cases = []
    semantic_metrics = []
    hybrid_metrics = []

    with psycopg.connect(database_url) as connection:
        for case in dataset:
            question = case["question"]
            query_vector = embed_query(question)

            semantic_results = search_chunks(
                connection,
                query_vector,
                candidate_k,
            )[:k]

            hybrid_results = search_chunks_hybrid(
                connection,
                query_vector,
                question,
                k=k,
                candidate_k=candidate_k,
            )

            relevant_chunks = case["relevant_chunks"]

            semantic_case_metrics = None
            hybrid_case_metrics = None

            if relevant_chunks:
                semantic_case_metrics = calculate_metrics(
                    semantic_results,
                    relevant_chunks,
                    k,
                )

                hybrid_case_metrics = calculate_metrics(
                    hybrid_results,
                    relevant_chunks,
                    k,
                )

                semantic_metrics.append(semantic_case_metrics)
                hybrid_metrics.append(hybrid_case_metrics)

            cases.append({
                "id": case["id"],
                "question": question,
                "category": case["category"],
                "answerable": case["answerable"],
                "semantic": {
                    "metrics": semantic_case_metrics,
                    "results": semantic_results,
                },
                "hybrid": {
                    "metrics": hybrid_case_metrics,
                    "results": hybrid_results,
                },
            })

    semantic_summary = summarize_metrics(semantic_metrics)
    hybrid_summary = summarize_metrics(hybrid_metrics)

    comparison = {
        metric: round(
            hybrid_summary[metric] - semantic_summary[metric],
            4,
        )
        for metric in semantic_summary
    }

    unsupported_cases = [
        {
            "id": case["id"],
            "question": case["question"],
            "semantic_top_result": (
                case["semantic"]["results"][0]
                if case["semantic"]["results"] else None
            ),
            "hybrid_top_result": (
                case["hybrid"]["results"][0]
                if case["hybrid"]["results"] else None
            ),
        }
        for case in cases
        if case["category"] == "unsupported"
    ]

    return {
        "summary": {
            "evaluated_questions": len(cases),
            "questions_with_relevant_labels": len(semantic_metrics),
            "k": k,
            "candidate_k": candidate_k,
            "semantic": semantic_summary,
            "hybrid": hybrid_summary,
            "hybrid_minus_semantic": comparison,
            "unsupported_questions": {
                "total": len(unsupported_cases),
                "cases": unsupported_cases,
                "note": (
                    "Retrieval results are shown for inspection. "
                    "No hybrid answerability threshold is applied."
                ),
            },
        },
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare semantic and hybrid retrieval quality."
    )

    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--candidate-k",
        type=int,
        default=None,
        help="Candidates retrieved by each method before fusion.",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")

    candidate_k = (
        args.candidate_k
        if args.candidate_k is not None
        else max(args.k * 2, args.k)
    )

    if candidate_k < args.k:
        parser.error("--candidate-k must be at least --k.")

    dataset = load_dataset(args.dataset)

    report = evaluate(
        dataset,
        args.k,
        candidate_k,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    summary = report["summary"]

    print("\n=== CommerceOps AI Retrieval Comparison ===")
    print(f"Questions evaluated: {summary['evaluated_questions']}")
    print(f"Questions with relevant labels: {summary['questions_with_relevant_labels']}")
    print(f"Final result count (k): {summary['k']}")
    print(f"Candidates per method: {summary['candidate_k']}")

    print("\nRetrieval metrics:")
    print(f"{'Metric':<20}{'Semantic':>12}{'Hybrid':>12}{'Difference':>14}")

    for metric in ("precision_at_k", "recall_at_k", "mrr"):
        print(
            f"{metric:<20}"
            f"{summary['semantic'][metric]:>12.4f}"
            f"{summary['hybrid'][metric]:>12.4f}"
            f"{summary['hybrid_minus_semantic'][metric]:>14.4f}"
        )

    print("\nUnsupported questions (retrieval inspection only):")

    for case in summary["unsupported_questions"]["cases"]:
        semantic_top = case["semantic_top_result"]
        hybrid_top = case["hybrid_top_result"]

        print(f"\n{case['id']}: {case['question']}")
        print(
            "  Semantic:",
            (
                f"{semantic_top['source']} "
                f"chunk {semantic_top['chunk_index']}"
                if semantic_top else "No results"
            ),
        )
        print(
            "  Hybrid:  ",
            (
                f"{hybrid_top['source']} "
                f"chunk {hybrid_top['chunk_index']}"
                if hybrid_top else "No results"
            ),
        )

    print(f"\nDetailed report saved to: {args.output}")


if __name__ == "__main__":
    main()
