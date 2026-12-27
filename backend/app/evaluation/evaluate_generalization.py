import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from app.llm.cloudflare import CloudflareProvider
from app.llm.ollama import OllamaProvider
from app.rag.evidence import assess_evidence as assess_two_stage
from app.rag.evidence_one_stage import assess_evidence as assess_one_stage

from app.rag.evidence_two_stage_v2 import (
    assess_evidence as assess_two_stage_v2,
)
from app.rag.evidence_candidate import (
    assess_evidence as assess_two_stage_candidate,
    build_candidates,
)
from app.rag.evidence_two_pass import (
    assess_evidence as assess_two_pass,
)
from app.rag.evidence_two_pass_selective import (
    assess_evidence as assess_two_pass_selective,
)
from app.rag.evidence_two_pass_isolated import (
    assess_evidence as assess_two_pass_isolated,
)
from app.rag.evidence_two_pass_v4 import (
    assess_evidence as assess_two_pass_v4,
)
from app.rag.evidence_two_pass_v5 import (
    assess_evidence as assess_two_pass_v5,
)
from app.rag.evidence_two_pass_v6 import (
    assess_evidence as assess_two_pass_v6,
)


LABELS = ["sufficient", "partial", "insufficient"]

EXPECTED_VERDICTS = {
    "supported": "sufficient",
    "partially_supported": "partial",
    "unsupported": "insufficient",
}

ASSESSORS = {
    "one_stage": assess_one_stage,
    "two_stage": assess_two_stage,
    "two_stage_v2": assess_two_stage_v2,
    "two_stage_candidate": assess_two_stage_candidate,
    "two_pass": assess_two_pass,
    "two_pass_selective": assess_two_pass_selective,
    "two_pass_isolated": assess_two_pass_isolated,
    "two_pass_v4": assess_two_pass_v4,
    "two_pass_v5": assess_two_pass_v5,
    "two_pass_v6": assess_two_pass_v6,
}

def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def canonical_hash(value):
    encoded = json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256_bytes(encoded)


def calculate_metrics(records):
    total = len(records)
    valid = [
        item for item in records
        if item["predicted_verdict"] in LABELS
    ]
    errors = [item for item in records if item not in valid]

    correct = sum(
        item["predicted_verdict"] == item["expected_verdict"]
        for item in valid
    )
    correct_all = sum(
        item["predicted_verdict"] == item["expected_verdict"]
        for item in records
    )

    matrix = {
        actual: {predicted: 0 for predicted in LABELS}
        for actual in LABELS
    }

    for item in valid:
        matrix[item["expected_verdict"]][item["predicted_verdict"]] += 1

    per_class = {}
    f1_values = []

    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(
            matrix[actual][label]
            for actual in LABELS
            if actual != label
        )
        fn = sum(
            matrix[label][predicted]
            for predicted in LABELS
            if predicted != label
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        support = sum(
            item["expected_verdict"] == label
            for item in records
        )
        valid_support = sum(
            item["expected_verdict"] == label
            for item in valid
        )

        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support_total": support,
            "support_with_valid_prediction": valid_support,
        }
        f1_values.append(f1)

    non_sufficient = [
        item for item in records
        if item["expected_verdict"] != "sufficient"
    ]
    expected_sufficient = [
        item for item in records
        if item["expected_verdict"] == "sufficient"
    ]

    false_acceptances = [
        item for item in valid
        if (
            item["expected_verdict"] != "sufficient"
            and item["predicted_verdict"] == "sufficient"
        )
    ]
    false_rejections = [
        item for item in valid
        if (
            item["expected_verdict"] == "sufficient"
            and item["predicted_verdict"] != "sufficient"
        )
    ]
    unsupported_cases = [
        item for item in records
        if item["category"] == "unsupported"
    ]
    unsupported_false_acceptances = [
        item for item in valid
        if (
            item["category"] == "unsupported"
            and item["predicted_verdict"] == "sufficient"
        )
    ]

    latencies = [item["latency_seconds"] for item in records]

    return {
        "case_count": total,
        "valid_assessment_count": len(valid),
        "assessment_error_count": len(errors),
        "assessment_coverage": round(len(valid) / total, 4) if total else 0.0,
        "accuracy_all_cases_errors_counted_in_denominator": (
            round(correct_all / total, 4) if total else 0.0
        ),
        "accuracy_valid_assessments_only": (
            round(correct / len(valid), 4) if valid else 0.0
        ),
        "macro_f1_valid_assessments_only": (
            round(sum(f1_values) / len(f1_values), 4)
            if f1_values else 0.0
        ),
        "per_class": per_class,
        "confusion_matrix_valid_assessments_only": matrix,
        "false_acceptance_count": len(false_acceptances),
        "false_acceptance_rate_among_non_sufficient_cases": (
            round(len(false_acceptances) / len(non_sufficient), 4)
            if non_sufficient else 0.0
        ),
        "false_acceptance_ids": [
            item["id"] for item in false_acceptances
        ],
        "false_rejection_count": len(false_rejections),
        "false_rejection_rate_among_expected_sufficient_cases": (
            round(len(false_rejections) / len(expected_sufficient), 4)
            if expected_sufficient else 0.0
        ),
        "false_rejection_ids": [
            item["id"] for item in false_rejections
        ],
        "unsupported_case_count": len(unsupported_cases),
        "unsupported_false_acceptance_count": len(
            unsupported_false_acceptances
        ),
        "unsupported_false_acceptance_rate": (
            round(
                len(unsupported_false_acceptances) / len(unsupported_cases),
                4,
            )
            if unsupported_cases else 0.0
        ),
        "unsupported_false_acceptance_ids": [
            item["id"] for item in unsupported_false_acceptances
        ],
        "latency_seconds": {
            "mean": round(statistics.mean(latencies), 3) if latencies else 0.0,
            "median": round(statistics.median(latencies), 3) if latencies else 0.0,
            "total": round(sum(latencies), 3),
        },
        "error_ids": [item["id"] for item in errors],
    }


def audit_quotes(records):
    checked = 0
    valid = 0
    invalid = []

    for record in records:
        if record["error"] is not None:
            continue

        context_contents = [
            item.get("content", "")
            for item in record["retrieved_context"]
            if isinstance(item.get("content"), str)
        ]

        for requirement in record["requirements"]:
            status = requirement.get("status")
            quote = requirement.get("evidence_quote")

            if status == "unsupported":
                checked += 1
                if quote is None:
                    valid += 1
                else:
                    invalid.append({
                        "id": record["id"],
                        "issue": "unsupported_requirement_has_quote",
                        "quote": quote,
                    })
                continue

            if status in {"supported", "partial", "contradicted"}:
                checked += 1
                if (
                    isinstance(quote, str)
                    and quote.strip()
                    and any(quote in content for content in context_contents)
                ):
                    valid += 1
                else:
                    invalid.append({
                        "id": record["id"],
                        "issue": "quote_not_found_exactly_in_retrieved_context",
                        "quote": quote,
                    })

    return {
        "requirements_checked": checked,
        "valid_requirement_quotes": valid,
        "invalid_requirement_quotes": len(invalid),
        "quote_validity": round(valid / checked, 4) if checked else None,
        "invalid_quote_details": invalid,
    }



def audit_candidate_quotes(records):
    checked = 0
    valid = 0
    invalid = []

    for record in records:
        if record["error"] is not None:
            continue

        candidates = record.get("candidates", [])

        # This audit applies only to candidate-based assessments.
        if "candidates" not in record:
            continue

        candidate_lookup = {
            item["id"]: item["content"]
            for item in candidates
        }

        context_contents = [
            item.get("content", "")
            for item in record["retrieved_context"]
            if isinstance(item.get("content"), str)
        ]

        for requirement in record["requirements"]:
            checked += 1

            status = requirement.get("status")
            candidate_ids = requirement.get("candidate_ids")
            quotes = requirement.get("evidence_quotes")

            issue = None

            if not isinstance(candidate_ids, list):
                issue = "candidate_ids_not_a_list"

            elif not isinstance(quotes, list):
                issue = "evidence_quotes_not_a_list"

            elif len(candidate_ids) != len(quotes):
                issue = "candidate_quote_count_mismatch"

            elif len(candidate_ids) != len(set(candidate_ids)):
                issue = "duplicate_candidate_ids"

            elif status == "unsupported":
                if candidate_ids or quotes:
                    issue = "unsupported_requirement_has_evidence"

            elif status in {"supported", "partial", "contradicted"}:
                if not candidate_ids:
                    issue = "resolved_requirement_has_no_candidates"
                else:
                    for candidate_id, quote in zip(candidate_ids, quotes):
                        if candidate_id not in candidate_lookup:
                            issue = "unknown_candidate_id"
                            break

                        expected_content = candidate_lookup[candidate_id]

                        if quote != expected_content:
                            issue = "quote_does_not_match_candidate"
                            break

                        if not any(
                            quote in content for content in context_contents
                        ):
                            issue = "candidate_quote_not_in_retrieved_context"
                            break

            else:
                issue = "invalid_requirement_status"

            if issue is None:
                valid += 1
            else:
                invalid.append({
                    "id": record["id"],
                    "requirement_id": requirement.get("id"),
                    "issue": issue,
                    "candidate_ids": candidate_ids,
                    "evidence_quotes": quotes,
                })

    return {
        "requirements_checked": checked,
        "valid_requirement_evidence": valid,
        "invalid_requirement_evidence": len(invalid),
        "evidence_integrity": round(valid / checked, 4) if checked else None,
        "invalid_evidence_details": invalid,
        "limitation": (
            "This audit verifies candidate references and exact quotation "
            "integrity. It does not establish semantic relevance or entailment."
        ),
    }


def audit_selective_evidence(records):
    """Audit selective candidate IDs and exact source quotation integrity."""

    requirements_checked = 0
    candidate_sources = {"stored": 0, "reconstructed": 0}

    channel_stats = {
        "positive": {"quotes": 0, "valid": 0, "invalid": []},
        "negative": {"quotes": 0, "valid": 0, "invalid": []},
    }
    invalid_requirements = []

    for record in records:
        if record.get("error") is not None:
            continue

        requirements = record.get("requirements", [])
        requirements_checked += len(requirements)

        if "candidates" in record:
            candidates = record["candidates"]
            candidate_sources["stored"] += 1
        else:
            candidates = build_candidates(
                record.get("retrieved_context", [])
            )
            candidate_sources["reconstructed"] += 1

        if not isinstance(candidates, list):
            candidates = []

        candidate_lookup = {
            item["id"]: item["content"]
            for item in candidates
            if isinstance(item, dict)
            and isinstance(item.get("id"), str)
            and isinstance(item.get("content"), str)
        }

        context_contents = [
            item.get("content", "")
            for item in record.get("retrieved_context", [])
            if isinstance(item, dict)
            and isinstance(item.get("content"), str)
        ]

        for requirement in requirements:
            requirement_id = requirement.get("id")
            requirement_valid = True

            for channel in ("positive", "negative"):
                stats = channel_stats[channel]
                ids = requirement.get(f"{channel}_candidate_ids")
                quotes = requirement.get(f"{channel}_evidence_quotes")

                issue = None

                if not isinstance(ids, list):
                    issue = "candidate_ids_not_a_list"
                elif not isinstance(quotes, list):
                    issue = "evidence_quotes_not_a_list"
                elif len(ids) != len(quotes):
                    issue = "candidate_quote_count_mismatch"
                elif any(not isinstance(item, str) for item in ids):
                    issue = "invalid_candidate_id_type"
                elif len(ids) != len(set(ids)):
                    issue = "duplicate_candidate_ids"

                if issue is not None:
                    requirement_valid = False
                    if isinstance(quotes, list):
                        stats["quotes"] += len(quotes)
                    stats["invalid"].append({
                        "case_id": record["id"],
                        "requirement_id": requirement_id,
                        "issue": issue,
                        "candidate_ids": ids,
                        "evidence_quotes": quotes,
                    })
                    continue

                for candidate_id, quote in zip(ids, quotes):
                    stats["quotes"] += 1
                    quote_issue = None

                    if candidate_id not in candidate_lookup:
                        quote_issue = "unknown_candidate_id"
                    elif not isinstance(quote, str) or not quote.strip():
                        quote_issue = "empty_or_invalid_quote"
                    elif quote != candidate_lookup[candidate_id]:
                        quote_issue = "quote_does_not_match_candidate"
                    elif not any(
                        quote in content for content in context_contents
                    ):
                        quote_issue = "quote_not_found_in_retrieved_context"

                    if quote_issue is None:
                        stats["valid"] += 1
                    else:
                        requirement_valid = False
                        stats["invalid"].append({
                            "case_id": record["id"],
                            "requirement_id": requirement_id,
                            "issue": quote_issue,
                            "candidate_id": candidate_id,
                            "evidence_quote": quote,
                        })

            if not requirement_valid:
                invalid_requirements.append({
                    "case_id": record["id"],
                    "requirement_id": requirement_id,
                })

    total_quotes = sum(
        stats["quotes"] for stats in channel_stats.values()
    )
    total_valid = sum(
        stats["valid"] for stats in channel_stats.values()
    )

    return {
        "requirements_checked": requirements_checked,
        "requirements_with_integrity_errors": len(invalid_requirements),
        "total_quotes": total_quotes,
        "valid_exact_quotes": total_valid,
        "invalid_quotes": total_quotes - total_valid,
        "quote_validity": (
            round(total_valid / total_quotes, 4)
            if total_quotes else None
        ),
        "candidate_sources": candidate_sources,
        "positive_evidence": {
            "quotes": channel_stats["positive"]["quotes"],
            "valid": channel_stats["positive"]["valid"],
            "invalid": channel_stats["positive"]["invalid"],
        },
        "negative_evidence": {
            "quotes": channel_stats["negative"]["quotes"],
            "valid": channel_stats["negative"]["valid"],
            "invalid": channel_stats["negative"]["invalid"],
        },
        "invalid_requirements": invalid_requirements,
        "limitation": (
            "This audit verifies candidate ID mapping and exact source "
            "quotation integrity. It does not establish semantic relevance, "
            "entailment, or classification correctness."
        ),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--architecture",
        choices=sorted(ASSESSORS),
        required=True,
    )
    parser.add_argument(
        "--artifact",
        default="/data/generalization/benchmark/retrieval_frozen_k5.json",
    )
    parser.add_argument(
        "--output",
        default=None,
    )
    parser.add_argument(
        "--provider", choices=["ollama", "cloudflare"], default="ollama"
    )
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    artifact_path = Path(args.artifact)
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Frozen retrieval artifact not found: {artifact_path}")

    artifact_bytes = artifact_path.read_bytes()
    artifact_hash = sha256_bytes(artifact_bytes)
    artifact = json.loads(artifact_bytes)

    cases = artifact.get("cases")
    if not isinstance(cases, list) or len(cases) != 60:
        raise ValueError("Expected exactly 60 cases in the frozen retrieval artifact.")

    output_path = Path(
        args.output
        or f"/data/generalization/evaluation/{args.architecture}_report.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Report already exists: {output_path}. "
            "Choose another --output or pass --overwrite deliberately."
        )

    seen_ids = set()
    category_counts = Counter()
    for case in cases:
        case_id = case.get("id")
        category = case.get("category")
        if not case_id or case_id in seen_ids:
            raise ValueError(f"Missing or duplicate question ID: {case_id}")
        if category not in EXPECTED_VERDICTS:
            raise ValueError(f"Unexpected category for {case_id}: {category}")
        if case.get("expected_verdict") != EXPECTED_VERDICTS[category]:
            raise ValueError(f"Expected verdict/category mismatch for {case_id}")
        if len(case.get("retrieved_context", [])) != 5:
            raise ValueError(f"{case_id} does not contain exactly five frozen chunks.")
        seen_ids.add(case_id)
        category_counts[category] += 1

    if category_counts != Counter({
        "supported": 20,
        "partially_supported": 20,
        "unsupported": 20,
    }):
        raise ValueError(f"Unexpected benchmark category counts: {category_counts}")

    if args.provider == "cloudflare":
        # Model comes from CLOUDFLARE_MODEL, as in production.
        provider = CloudflareProvider(timeout=args.timeout)
        args.model = provider.model
        args.temperature = 0.0
        args.seed = None
    else:
        provider = OllamaProvider(
            model=args.model,
            timeout=args.timeout,
            temperature=args.temperature,
            seed=args.seed,
        )
    assessor = ASSESSORS[args.architecture]

    print(f"Architecture: {args.architecture}")
    print(f"Model: {args.model}")
    print(f"Frozen artifact SHA-256: {artifact_hash}")
    print(f"Cases: {len(cases)}")
    print("Starting evaluation. Do not interrupt unless necessary.")

    records = []

    for index, case in enumerate(cases, start=1):
        question = case["question"]
        context = case["retrieved_context"]
        started = time.perf_counter()

        record = {
            "id": case["id"],
            "category": case["category"],
            "expected_verdict": case["expected_verdict"],
            "predicted_verdict": None,
            "reason": None,
            "requirements": [],
            "error": None,
            "latency_seconds": None,
            "retrieved_context_sha256": canonical_hash(context),
            "retrieved_context": context,
        }

        try:
            result = assessor(
                question=question,
                results=context,
                provider=provider,
            )
            record["predicted_verdict"] = result.get("verdict")
            record["reason"] = result.get("reason")
            record["requirements"] = result.get("requirements", [])
            if args.architecture in {
                "two_stage_candidate",
                "two_pass_selective",
                "two_pass_isolated",
                "two_pass_v4",
                "two_pass_v5",
                "two_pass_v6",
            }:
                record["candidates"] = result.get("candidates", [])

            if record["predicted_verdict"] not in LABELS:
                raise ValueError(
                    f"Assessor returned an invalid verdict: "
                    f"{record['predicted_verdict']}"
                )

        except Exception as error:
            record["error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }

        record["latency_seconds"] = round(
            time.perf_counter() - started,
            3,
        )
        records.append(record)

        status = (
            record["predicted_verdict"]
            if record["error"] is None
            else f"ERROR: {record['error']['type']}"
        )
        print(
            f"[{index:02d}/60] {case['id']} "
            f"expected={case['expected_verdict']} "
            f"predicted={status} "
            f"time={record['latency_seconds']:.2f}s",
            flush=True,
        )

    report = {
        "metadata": {
            "experiment": "Morrow Market exploratory benchmark evaluation",
            "architecture": args.architecture,
            "provider": args.provider,
            "model": args.model,
            "temperature": args.temperature,
            "seed": args.seed,
            "timeout_seconds": args.timeout,
            "retrieval_artifact": str(artifact_path),
            "retrieval_artifact_sha256": artifact_hash,
            "dataset_sha256": artifact.get("metadata", {}).get(
                "dataset_sha256"
            ),
            "retrieval_method": artifact.get("metadata", {}).get(
                "retrieval_method"
            ),
            "top_k": artifact.get("metadata", {}).get("top_k"),
            "case_count": len(cases),
            "category_counts": dict(category_counts),
            "started_or_completed_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "protocol": (
                "Every case uses the exact retrieved_context from the "
                "same frozen retrieval artifact. No retrieval or embedding "
                "is performed by this evaluator."
            ),
        },
        "metrics": calculate_metrics(records),
        "quote_audit": (
            audit_selective_evidence(records)
            if args.architecture in {
                "two_pass_selective",
                "two_pass_isolated",
                "two_pass_v4",
                "two_pass_v5",
                "two_pass_v6",
            }
            else audit_quotes(records)
        ),
        "cases": records,
    }

    if args.architecture == "two_stage_candidate":
        report["candidate_quote_audit"] = audit_candidate_quotes(records)

    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n===== SUMMARY =====")
    print(json.dumps(report["metrics"], indent=2))
    print("\n===== QUOTE AUDIT =====")
    print(json.dumps(report["quote_audit"], indent=2))
    print(f"\nReport saved to: {output_path}")


if __name__ == "__main__":
    main()
