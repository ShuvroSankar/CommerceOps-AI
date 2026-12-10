import json

import pytest

from app.evaluation import evaluate_answer_quality as runner


def sample_case():
    return {
        "id": "AQ001",
        "question": "How long does delivery take outside Dhaka?",
        "expected_outcome": "answer",
        "reference_answer": "Delivery takes 3-5 business days.",
        "required_facts": ["Delivery takes 3-5 business days."],
        "forbidden_claims": ["Delivery takes 3-5 calendar days."],
        "expected_sources": ["policies/shipping_policy.txt"],
    }


class FakeConnection:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def test_load_dataset(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps([sample_case()]),
        encoding="utf-8",
    )

    result = runner.load_dataset(path)

    assert len(result) == 1
    assert result[0]["id"] == "AQ001"


def test_evaluate_records_successful_case(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://fake")

    monkeypatch.setattr(
        runner.psycopg,
        "connect",
        lambda url: FakeConnection(),
    )

    monkeypatch.setattr(
        runner,
        "generate_answer",
        lambda **kwargs: {
            "answer": "Delivery takes 3-5 business days.",
            "sources": [
                {"source": "policies/shipping_policy.txt"}
            ],
            "evaluation_trace": {
                "evidence_verdict": "sufficient",
                "retrieved_context": [
                    {
                        "source": "policies/shipping_policy.txt",
                        "content": "Outside Dhaka: 3-5 business days.",
                        "score": 0.8,
                    }
                ],
            },
        },
    )

    monkeypatch.setattr(
        runner,
        "judge_answer",
        lambda **kwargs: {
            "correctness": 2,
            "groundedness": 2,
            "completeness": 2,
            "abstention_quality": None,
            "unsupported_claims": [],
            "missing_facts": [],
            "forbidden_claims_detected": [],
            "reason": "Fully supported.",
        },
    )

    report = runner.evaluate([sample_case()], k=5)

    assert report["summary"]["questions_requested"] == 1
    assert report["summary"]["successfully_evaluated"] == 1
    assert report["summary"]["evaluation_errors"] == 0

    case = report["cases"][0]

    assert case["predicted_outcome"] == "answer"
    assert case["evidence_verdict"] == "sufficient"
    assert case["source_coverage"]["score"] == 2
    assert case["judgment"]["correctness"] == 2
    assert len(case["retrieved_context"]) == 1

    assert case["retrieved_context"][0]["source"] == (
        "policies/shipping_policy.txt"
    )

    assert case["retrieved_context"][0]["content"] == (
        "Outside Dhaka: 3-5 business days."
    )

    assert case["retrieved_context"][0]["score"] == 0.8


def test_evaluate_continues_after_pipeline_error(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://fake")

    monkeypatch.setattr(
        runner.psycopg,
        "connect",
        lambda url: FakeConnection(),
    )

    def fake_generate_answer(**kwargs):
        if "first" in kwargs["question"]:
            raise RuntimeError("Simulated pipeline failure")

        return {
            "answer": "Delivery takes 3-5 business days.",
            "sources": [],
            "evaluation_trace": {
                "evidence_verdict": "sufficient",
                "retrieved_context": [],
            },
        }

    monkeypatch.setattr(
        runner,
        "generate_answer",
        fake_generate_answer,
    )

    monkeypatch.setattr(
        runner,
        "judge_answer",
        lambda **kwargs: {
            "correctness": 2,
            "groundedness": 2,
            "completeness": 2,
            "abstention_quality": None,
            "unsupported_claims": [],
            "missing_facts": [],
            "forbidden_claims_detected": [],
            "reason": "Valid judgment.",
        },
    )

    first = sample_case()
    first["question"] = "first question"

    second = sample_case()
    second["id"] = "AQ002"
    second["question"] = "second question"

    report = runner.evaluate([first, second], k=5)

    assert len(report["cases"]) == 2
    assert report["cases"][0]["pipeline_error"] is not None
    assert report["cases"][1]["judgment"] is not None
    assert report["summary"]["pipeline_errors"] == 1


def test_evaluate_requires_database_url(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)

    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        runner.evaluate([sample_case()])
def test_assessment_error_is_recorded_as_pipeline_error(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://fake")
    monkeypatch.setattr(
        runner.psycopg,
        "connect",
        lambda url: FakeConnection(),
    )

    judge_calls = []

    monkeypatch.setattr(
        runner,
        "generate_answer",
        lambda **kwargs: {
            "answer": "I couldn't find enough information to answer that.",
            "sources": [],
            "evaluation_trace": {
                "evidence_verdict": "assessment_error",
                "assessment_attempts": 2,
                "retrieved_context": [],
            },
        },
    )

    def fake_judge(**kwargs):
        judge_calls.append(kwargs)
        pytest.fail("Judge must not run after an assessment error.")

    monkeypatch.setattr(runner, "judge_answer", fake_judge)

    report = runner.evaluate([sample_case()], k=5)

    case = report["cases"][0]

    assert case["predicted_outcome"] is None
    assert case["evidence_verdict"] is None
    assert case["pipeline_error"] == (
        "Unexpected evidence verdict: assessment_error"
    )
    assert case["judgment"] is None

    assert report["summary"]["pipeline_errors"] == 1
    assert report["summary"]["successfully_evaluated"] == 0
    assert judge_calls == []
