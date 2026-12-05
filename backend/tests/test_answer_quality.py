import json

import pytest

from app.evaluation.answer_quality import (
    AnswerQualityEvaluationError,
    _validate_judgment,
    calculate_answer_quality_metrics,
    calculate_source_coverage,
    judge_answer,
)


def valid_judgment(expected_outcome="answer"):
    return {
        "correctness": 2,
        "groundedness": 2,
        "completeness": 2,
        "abstention_quality": (
            2 if expected_outcome == "abstain" else None
        ),
        "unsupported_claims": [],
        "missing_facts": [],
        "forbidden_claims_detected": [],
        "reason": "The answer is supported by the reference context.",
    }


class FakeJudge:
    def __init__(self, response):
        self.response = response
        self.called = False
        self.kwargs = None

    def generate(self, **kwargs):
        self.called = True
        self.kwargs = kwargs
        return self.response


def test_source_coverage_all_expected_sources_present():
    result = calculate_source_coverage(
        ["policies/shipping_policy.txt"],
        [{"source": "policies/shipping_policy.txt"}],
    )

    assert result["score"] == 2
    assert result["missing_sources"] == []


def test_source_coverage_partially_present():
    result = calculate_source_coverage(
        [
            "policies/shipping_policy.txt",
            "operations/customer_faq.txt",
        ],
        [{"source": "policies/shipping_policy.txt"}],
    )

    assert result["score"] == 1
    assert result["missing_sources"] == [
        "operations/customer_faq.txt"
    ]


def test_source_coverage_no_expected_sources_and_no_actual_sources():
    result = calculate_source_coverage([], [])

    assert result["score"] == 2
    assert result["missing_sources"] == []


def test_source_coverage_unexpected_source_for_abstention():
    result = calculate_source_coverage(
        [],
        [{"source": "policies/shipping_policy.txt"}],
    )

    assert result["score"] == 0


def test_judge_answer_accepts_valid_json_judgment():
    fake = FakeJudge(json.dumps(valid_judgment()))

    case = {
        "question": "How long does delivery take outside Dhaka?",
        "expected_outcome": "answer",
        "reference_answer": "Delivery takes 3-5 business days.",
        "required_facts": ["Delivery takes 3-5 business days."],
        "forbidden_claims": ["Delivery takes 3-5 calendar days."],
    }

    result = judge_answer(
        case=case,
        answer="Delivery takes 3-5 business days.",
        retrieved_context=[
            {
                "source": "policies/shipping_policy.txt",
                "content": "Outside Dhaka: 3-5 business days.",
                "score": 0.8,
            }
        ],
        provider=fake,
    )

    assert result["correctness"] == 2
    assert result["groundedness"] == 2
    assert result["completeness"] == 2
    assert result["abstention_quality"] is None
    assert fake.called is True
    assert fake.kwargs["response_format"] == "json"


def test_judge_answer_rejects_invalid_json():
    fake = FakeJudge("not valid JSON")

    case = {
        "question": "Who is the CEO?",
        "expected_outcome": "abstain",
        "reference_answer": "The documents do not identify the CEO.",
        "required_facts": ["The CEO identity is unavailable."],
        "forbidden_claims": ["Any invented CEO name."],
    }

    with pytest.raises(AnswerQualityEvaluationError):
        judge_answer(
            case=case,
            answer="I don't know.",
            retrieved_context=[],
            provider=fake,
        )


def test_judge_answer_rejects_missing_judgment_fields():
    judgment = valid_judgment()
    del judgment["groundedness"]
    fake = FakeJudge(json.dumps(judgment))

    case = {
        "question": "How long does delivery take?",
        "expected_outcome": "answer",
        "reference_answer": "3-5 business days.",
        "required_facts": ["3-5 business days."],
        "forbidden_claims": [],
    }

    with pytest.raises(AnswerQualityEvaluationError):
        judge_answer(
            case=case,
            answer="3-5 business days.",
            retrieved_context=[],
            provider=fake,
        )


def test_metrics_count_evaluation_errors_as_failures():
    cases = [
        {
            "expected_outcome": "answer",
            "predicted_outcome": "answer",
            "judgment": valid_judgment(),
            "source_coverage": {"score": 2},
        },
        {
            "expected_outcome": "abstain",
            "predicted_outcome": "answer",
            "judgment": None,
            "source_coverage": {"score": 0},
            "error": "Judge unavailable",
        },
    ]

    metrics = calculate_answer_quality_metrics(cases)

    assert metrics["questions_requested"] == 2
    assert metrics["successfully_evaluated"] == 1
    assert metrics["evaluation_errors"] == 1
    assert metrics["evaluation_coverage"] == 0.5
    assert metrics["outcome_correct"] == 1
    assert metrics["outcome_accuracy"] == 0.5
    assert metrics["average_source_coverage_score"] == 1.0
    assert metrics["unsupported_claim_count"] == 0
    assert metrics["confirmed_forbidden_claim_count"] == 0
    assert metrics["forbidden_claim_review_count"] == 0

def test_empty_metrics_are_handled():
    metrics = calculate_answer_quality_metrics([])

    assert metrics["questions_requested"] == 0
    assert metrics["evaluation_coverage"] == 0.0
    assert metrics["outcome_accuracy"] == 0.0
    assert metrics["average_source_coverage_score"] is None



def test_invalid_forbidden_claim_quote_is_preserved_for_review():
    case = {
        "expected_outcome": "answer",
        "forbidden_claims": [
            "Delivery takes 3-5 calendar days."
        ],
    }

    judgment = valid_judgment()
    judgment["forbidden_claims_detected"] = [
        {
            "claim": "Delivery takes 3-5 calendar days.",
            "evidence_quote": "Delivery takes 3-5 calendar days.",
        }
    ]

    result = _validate_judgment(
        judgment,
        case,
        "Delivery takes 3-5 business days.",
    )

    assert result["forbidden_claims_detected"] == []
    assert len(result["forbidden_claims_review"]) == 1
    assert result["forbidden_claims_review"][0]["checklist_match"] is True
    assert result["forbidden_claims_review"][0]["exact_quote"] is False


def test_valid_quote_is_still_only_a_review_candidate():
    answer = "Delivery takes 3-5 calendar days."

    case = {
        "expected_outcome": "answer",
        "forbidden_claims": [
            "Delivery takes 3-5 calendar days."
        ],
    }

    judgment = valid_judgment()
    judgment["forbidden_claims_detected"] = [
        {
            "claim": "Delivery takes 3-5 calendar days.",
            "evidence_quote": answer,
        }
    ]

    result = _validate_judgment(judgment, case, answer)

    assert result["forbidden_claims_detected"] == []
    assert result["forbidden_claims_review"][0]["exact_quote"] is True



def test_forbidden_claim_not_in_checklist_is_flagged_for_review():
    case = {
        "expected_outcome": "answer",
        "forbidden_claims": [
            "Delivery takes 3-5 calendar days."
        ],
    }

    judgment = valid_judgment()
    judgment["forbidden_claims_detected"] = [
        {
            "claim": "Delivery is guaranteed.",
            "evidence_quote": "Delivery is guaranteed.",
        }
    ]

    result = _validate_judgment(
        judgment,
        case,
        "Delivery is guaranteed.",
    )

    assert result["forbidden_claims_detected"] == []
    assert len(result["forbidden_claims_review"]) == 1
    assert result["forbidden_claims_review"][0]["checklist_match"] is False
    assert result["forbidden_claims_review"][0]["exact_quote"] is True


def test_correct_abstention_scores_all_quality_dimensions():
    case = {
        "expected_outcome": "abstain",
        "forbidden_claims": [],
    }
    judgment = valid_judgment("abstain")

    result = _validate_judgment(
        judgment,
        case,
        "I couldn't find enough information to answer reliably.",
    )

    assert result["correctness"] == 2
    assert result["groundedness"] == 2
    assert result["completeness"] == 2
    assert result["abstention_quality"] == 2
