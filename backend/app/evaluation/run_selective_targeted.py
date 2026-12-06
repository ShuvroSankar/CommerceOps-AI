import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from app.llm.ollama import OllamaProvider
from app.rag.evidence_two_pass_selective import assess_evidence


ARTIFACT = Path("/data/generalization/benchmark/retrieval_frozen_k5.json")
OUTPUT = Path(
    "/data/generalization/evaluation/"
    "two_pass_selective_five_case_diagnostic_v4.json"
)
TARGET_IDS = ["G013", "G026", "G038", "G039", "G040"]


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


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Report already exists: {OUTPUT}")

    artifact_bytes = ARTIFACT.read_bytes()
    artifact = json.loads(artifact_bytes)

    cases_by_id = {
        case["id"]: case
        for case in artifact["cases"]
    }

    missing = set(TARGET_IDS) - set(cases_by_id)
    if missing:
        raise ValueError(f"Missing target cases: {sorted(missing)}")

    provider = OllamaProvider(
        model="qwen2.5:3b",
        timeout=120,
        temperature=0.0,
        seed=42,
    )

    records = []

    print("Architecture: two_pass_selective")
    print("Model: qwen2.5:3b")
    print(f"Frozen artifact SHA-256: {sha256_bytes(artifact_bytes)}")
    print(f"Target cases: {TARGET_IDS}")
    print("Starting targeted diagnostic.", flush=True)

    for index, case_id in enumerate(TARGET_IDS, start=1):
        case = cases_by_id[case_id]
        context = case["retrieved_context"]
        started = time.perf_counter()

        record = {
            "id": case_id,
            "question": case["question"],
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
            result = assess_evidence(
                question=case["question"],
                results=context,
                provider=provider,
            )
            record["predicted_verdict"] = result.get("verdict")
            record["reason"] = result.get("reason")
            record["requirements"] = result.get("requirements", [])
            record["candidates"] = result.get("candidates", [])

            if record["predicted_verdict"] not in {
                "sufficient", "partial", "insufficient"
            }:
                raise ValueError(
                    f"Invalid verdict: {record['predicted_verdict']}"
                )

        except Exception as error:
            record["error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }

        record["latency_seconds"] = round(
            time.perf_counter() - started, 3
        )
        records.append(record)

        status = (
            record["predicted_verdict"]
            if record["error"] is None
            else f"ERROR: {record['error']['type']}"
        )
        print(
            f"[{index}/5] {case_id} "
            f"expected={case['expected_verdict']} "
            f"predicted={status} "
            f"time={record['latency_seconds']:.2f}s",
            flush=True,
        )

    report = {
        "metadata": {
            "experiment": "Morrow Market targeted exploratory diagnostic",
            "architecture": "two_pass_selective",
            "model": "qwen2.5:3b",
            "temperature": 0.0,
            "seed": 42,
            "timeout_seconds": 120,
            "retrieval_artifact": str(ARTIFACT),
            "retrieval_artifact_sha256": sha256_bytes(artifact_bytes),
            "dataset_sha256": artifact.get("metadata", {}).get(
                "dataset_sha256"
            ),
            "case_count": len(records),
            "target_ids": TARGET_IDS,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol": (
                "Targeted exploratory diagnostic using the exact frozen "
                "retrieved_context records. Not an independent test set."
            ),
        },
        "cases": records,
    }

    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    successful = [
        item for item in records if item["error"] is None
    ]
    correct = sum(
        item["predicted_verdict"] == item["expected_verdict"]
        for item in successful
    )

    print("\n===== SUMMARY =====")
    print(f"Successful assessments: {len(successful)}/5")
    print(f"Correct among successful: {correct}/{len(successful)}")
    print(
        "Mean latency:",
        round(
            sum(item["latency_seconds"] for item in records) / len(records),
            2,
        ),
        "seconds",
    )
    print(f"Saved report: {OUTPUT}")


if __name__ == "__main__":
    main()
