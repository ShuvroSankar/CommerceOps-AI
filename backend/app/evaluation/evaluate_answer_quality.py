import argparse
import json
import os
from pathlib import Path

import psycopg

from app.evaluation.answer_quality import (
    calculate_answer_quality_metrics,
    calculate_source_coverage,
    get_judge_model,
    judge_answer,
)
from app.rag.pipeline import generate_answer


DEFAULT_DATASET = Path("/data/evaluation/answer_quality_eval.json")
DEFAULT_OUTPUT = Path(
    "/data/evaluation/answer_quality_eval_report.json"
)

VERDICT_TO_OUTCOME = {
    "sufficient": "answer",
    "partial": "qualified_answer",
    "insufficient": "abstain",
    "no_results": "abstain",
    "low_relevance": "abstain",
}


def load_dataset(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def evaluate(dataset: list[dict], k: int = 5) -> dict:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "DATABASE_URL environment variable is not set."
        )

    cases = []

    with psycopg.connect(database_url) as connection:
        for case in dataset:
            record = {
                "id": case["id"],
                "question": case["question"],
                "expected_outcome": case["expected_outcome"],
                "predicted_outcome": None,
                "answer": None,
                "evidence_verdict": None,
                "retrieved_context": [],
                "sources": [],
                "source_coverage": None,
                "judgment": None,
                "pipeline_error": None,
                "judge_error": None,
            }

            try:
                result = generate_answer(
                    connection=connection,
                    question=case["question"],
                    k=k,
                    include_evaluation_trace=True,
                )

                trace = result["evaluation_trace"]
                record["retrieved_context"] = trace.get(
                        "retrieved_context", []
                )


                verdict = trace["evidence_verdict"]
                predicted_outcome = VERDICT_TO_OUTCOME.get(verdict)

                if predicted_outcome is None:
                    raise ValueError(
                        f"Unexpected evidence verdict: {verdict}"
                    )

                record["answer"] = result["answer"]
                record["evidence_verdict"] = verdict
                record["predicted_outcome"] = predicted_outcome
                record["sources"] = result["sources"]

                record["source_coverage"] = (
                    calculate_source_coverage(
                        case.get("expected_sources", []),
                        result["sources"],
                    )
                )

            except Exception as error:
                record["pipeline_error"] = str(error)
                cases.append(record)

                print(
                    f"{case['id']}: PIPELINE ERROR: {error}"
                )
                continue

            try:
                judgment = judge_answer(
                    case=case,
                    answer=record["answer"],
                    retrieved_context=trace["retrieved_context"],
                )

                record["judgment"] = judgment

            except Exception as error:
                record["judge_error"] = str(error)

            cases.append(record)

            judge_status = (
                "OK" if record["judgment"] is not None else "JUDGE ERROR"
            )

            print(
                f"{case['id']}: "
                f"expected={record['expected_outcome']}, "
                f"predicted={record['predicted_outcome']}, "
                f"judge={judge_status}"
            )

    summary = calculate_answer_quality_metrics(cases)

    summary["k"] = k
    summary["answer_model"] = os.getenv(
        "OLLAMA_MODEL",
        "qwen2.5:3b",
    )
    summary["judge_model"] = get_judge_model()

    summary["pipeline_errors"] = sum(
        case["pipeline_error"] is not None
        for case in cases
    )

    summary["judge_errors"] = sum(
        case["judge_error"] is not None
        for case in cases
    )

    return {
        "summary": summary,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CommerceOps AI answer quality."
    )

    parser.add_argument(
        "--k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")

    dataset = load_dataset(args.dataset)

    if not dataset:
        parser.error("The evaluation dataset is empty.")

    report = evaluate(dataset, args.k)

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )

    summary = report["summary"]

    print("\n=== CommerceOps AI Answer Quality Evaluation ===")
    print(f"Answer model: {summary['answer_model']}")
    print(f"Judge model: {summary['judge_model']}")
    print(f"Questions requested: {summary['questions_requested']}")
    print(f"Successfully evaluated: {summary['successfully_evaluated']}")
    print(f"Evaluation coverage: {summary['evaluation_coverage']}")
    print(f"Evaluation errors: {summary['evaluation_errors']}")
    print(f"Pipeline errors: {summary['pipeline_errors']}")
    print(f"Judge errors: {summary['judge_errors']}")
    print(f"Outcome accuracy: {summary['outcome_accuracy']}")

    print("\nQuality dimensions:")

    for dimension, metrics in summary["quality_dimensions"].items():
        print(f"  {dimension}: {metrics}")

    print("\nSource coverage:")
    print(
        "  Average score:",
        summary["average_source_coverage_score"],
    )
    print("\nClaim checks:")
    print(
        "  Confirmed forbidden claims:",
        summary["confirmed_forbidden_claim_count"],
    )
    print(
        "  Forbidden claims requiring review:",
        summary["forbidden_claim_review_count"],
    )
    print(
        "  Unsupported claims:",
        summary["unsupported_claim_count"],
    )
    print(f"\nDetailed report saved to: {args.output}")


if __name__ == "__main__":
    main()
