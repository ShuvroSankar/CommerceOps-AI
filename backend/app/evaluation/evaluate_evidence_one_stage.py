
import argparse
import json
import os
from pathlib import Path

import psycopg

from app.embeddings.model import embed_query
from app.llm.ollama import LLMProviderError
from app.rag.evidence_one_stage import (
    EvidenceAssessmentError,
    assess_evidence,
)
from app.retrieval.search import search_chunks


DEFAULT_DATASET = Path("/data/evaluation/retrieval_eval.json")
DEFAULT_OUTPUT = Path("/data/evaluation/evidence_one_stage_eval_report.json")

EXPECTED_VERDICTS = {
    "supported": "sufficient",
    "partially_supported": "partial",
    "unsupported": "insufficient",
}

VERDICTS = ("sufficient", "partial", "insufficient")


def load_dataset(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def calculate_classification_metrics(cases: list[dict]) -> dict:
    """Calculate classification metrics and account for assessment failures."""
    valid_cases = [
        case for case in cases
        if case.get("predicted_verdict") in VERDICTS
    ]

    confusion_matrix = {
        expected: {predicted: 0 for predicted in VERDICTS}
        for expected in VERDICTS
    }

    for case in valid_cases:
        confusion_matrix[case["expected_verdict"]][
            case["predicted_verdict"]
        ] += 1

    requested = len(cases)
    successful = len(valid_cases)
    correct = sum(
        case["expected_verdict"] == case["predicted_verdict"]
        for case in valid_cases
    )
    errors = requested - successful

    per_class = {}
    for verdict in VERDICTS:
        true_positive = confusion_matrix[verdict][verdict]
        false_positive = sum(
            confusion_matrix[other][verdict]
            for other in VERDICTS
            if other != verdict
        )
        false_negative = sum(
            confusion_matrix[verdict][other]
            for other in VERDICTS
            if other != verdict
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[verdict] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": sum(confusion_matrix[verdict].values()),
        }

    false_acceptance = [
        case for case in valid_cases
        if case["expected_verdict"] != "sufficient"
        and case["predicted_verdict"] == "sufficient"
    ]
    false_rejection = [
        case for case in valid_cases
        if case["expected_verdict"] == "sufficient"
        and case["predicted_verdict"] != "sufficient"
    ]

    return {
        "questions_requested": requested,
        "evaluated_cases": successful,
        "successful_assessments": successful,
        "assessment_errors": errors,
        "assessment_coverage": (
            round(successful / requested, 4) if requested else 0.0
        ),
        "correct_cases": correct,
        "accuracy": round(correct / requested, 4) if requested else 0.0,
        "valid_assessment_accuracy": (
            round(correct / successful, 4) if successful else 0.0
        ),
        "confusion_matrix": confusion_matrix,
        "per_class": per_class,
        "false_acceptance_count": len(false_acceptance),
        "false_acceptance_cases": [
            case["id"] for case in false_acceptance
        ],
        "false_rejection_count": len(false_rejection),
        "false_rejection_cases": [
            case["id"] for case in false_rejection
        ],
        "unsupported_false_acceptance_count": sum(
            case["category"] == "unsupported"
            for case in false_acceptance
        ),
    }


def evaluate(dataset: list[dict], k: int) -> dict:
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError("DATABASE_URL environment variable is not set.")

    cases = []

    with psycopg.connect(database_url) as connection:
        for case in dataset:
            question = case["question"]
            category = case["category"]

            if category not in EXPECTED_VERDICTS:
                raise ValueError(
                    f"Unknown evaluation category: {category}"
                )

            query_vector = embed_query(question)
            results = search_chunks(connection, query_vector, k)

            expected_verdict = EXPECTED_VERDICTS[category]

            record = {
                "id": case["id"],
                "question": question,
                "category": category,
                "expected_verdict": expected_verdict,
                "retrieved_results": len(results),
                "top_results": results,
                "predicted_verdict": None,
                "reason": None,
                "requirements": [],
                "error": None,
            }

            try:
                assessment = assess_evidence(question, results)

                record["predicted_verdict"] = assessment["verdict"]
                record["reason"] = assessment["reason"]
                record["requirements"] = assessment.get(
                    "requirements", []
                )

            except (EvidenceAssessmentError, LLMProviderError) as error:
                record["error"] = str(error)

            cases.append(record)

            predicted = record["predicted_verdict"]
            print(
                f"{case['id']}: expected={expected_verdict}, "
                f"predicted={predicted or 'ERROR'}"
            )

    summary = calculate_classification_metrics(cases)
    summary["k"] = k
    summary["model"] = (
        os.getenv("EVIDENCE_OLLAMA_MODEL")
        or os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    )

    return {
        "summary": summary,
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate CommerceOps AI evidence assessment."
    )

    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be at least 1.")

    dataset = load_dataset(args.dataset)
    report = evaluate(dataset, args.k)
    report["metadata"] = {
        "architecture": "one_stage_requirement_assessment",
        "dataset": str(args.dataset),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    summary = report["summary"]

    print("\n=== CommerceOps AI Evidence Evaluation ===")
    print(f"Model: {summary['model']}")
    print(f"Questions requested: {summary['questions_requested']}")
    print(f"Successfully assessed: {summary['evaluated_cases']}")
    print(f"Assessment errors: {summary['assessment_errors']}")
    print(f"Accuracy: {summary['accuracy']}")

    print("\nConfusion matrix:")
    for expected, predictions in summary["confusion_matrix"].items():
        print(f"  {expected}: {predictions}")

    print("\nClassification errors:")
    print(
        "  False acceptance:",
        summary["false_acceptance_count"],
        summary["false_acceptance_cases"],
    )
    print(
        "  False rejection:",
        summary["false_rejection_count"],
        summary["false_rejection_cases"],
    )
    print(
        "  Unsupported false acceptance:",
        summary["unsupported_false_acceptance_count"],
    )

    print("\nPer-class metrics:")
    for verdict, metrics in summary["per_class"].items():
        print(f"  {verdict}: {metrics}")

    print(f"\nDetailed report saved to: {args.output}")


if __name__ == "__main__":
    main()
