
import pytest

from app.rag.evidence import (
    EvidenceAssessmentError,
    assess_evidence,
)


class FakeProvider:
    def __init__(self, response):
        self.response = response
        self.called = False
        self.system_prompt = None
        self.user_prompt = None
    def generate(
        self,
        system_prompt,
        user_prompt,
        response_format=None,
    ):
        self.called = True
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        self.response_format = response_format
        return self.response


SAMPLE_RESULTS = [
    {
        "source": "policies/shipping_policy.txt",
        "section": "2. Delivery Time",
        "chunk_index": 1,
        "content": "Delivery outside Dhaka takes 3-5 business days.",
        "score": 0.7621,
    }
]


def test_sufficient_evidence():
    provider = FakeProvider(
        '{"verdict": "sufficient", "reason": "Delivery time is stated."}'
    )

    result = assess_evidence(
        "How long does delivery take outside Dhaka?",
        SAMPLE_RESULTS,
        provider,
    )

    assert result["verdict"] == "sufficient"
    assert provider.called is True
    assert provider.response_format == "json"

def test_partial_evidence():
    provider = FakeProvider(
        '{"verdict": "partial", "reason": "Weather delay duration is absent."}'
    )

    result = assess_evidence(
        "How long will delivery take during severe weather?",
        SAMPLE_RESULTS,
        provider,
    )

    assert result["verdict"] == "partial"


def test_insufficient_evidence():
    provider = FakeProvider(
        '{"verdict": "insufficient", "reason": "No weather information."}'
    )

    result = assess_evidence(
        "What is the weather in Dhaka today?",
        SAMPLE_RESULTS,
        provider,
    )

    assert result["verdict"] == "insufficient"


def test_empty_results_skip_provider():
    provider = FakeProvider("{}")

    result = assess_evidence(
        "Who is the CEO?",
        [],
        provider,
    )

    assert result["verdict"] == "insufficient"
    assert provider.called is False


def test_invalid_json_raises_error():
    provider = FakeProvider("not json")

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "What is the delivery time?",
            SAMPLE_RESULTS,
            provider,
        )
def test_non_string_verdict_raises_error():
    provider = FakeProvider(
        '{"verdict": [], "reason": "Invalid verdict type."}'
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "What is the delivery time?",
            SAMPLE_RESULTS,
            provider,
        )

def test_invalid_verdict_raises_error():
    provider = FakeProvider(
        '{"verdict": "maybe", "reason": "Unclear."}'
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "What is the delivery time?",
            SAMPLE_RESULTS,
            provider,
        )


def test_empty_question_is_rejected():
    with pytest.raises(ValueError):
        assess_evidence(
            " ",
            SAMPLE_RESULTS,
            FakeProvider("{}"),
        )


def test_extra_json_field_is_rejected():
    provider = FakeProvider(
        '{"verdict":"sufficient","reason":"Supported.",'
        '"extra":"unexpected"}'
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "What is the delivery time?",
            SAMPLE_RESULTS,
            provider,
        )


def test_missing_json_field_is_rejected():
    provider = FakeProvider('{"verdict":"sufficient"}')

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "What is the delivery time?",
            SAMPLE_RESULTS,
            provider,
        )


def test_empty_reason_is_rejected():
    provider = FakeProvider(
        '{"verdict":"sufficient","reason":"  "}'
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "What is the delivery time?",
            SAMPLE_RESULTS,
            provider,
        )
