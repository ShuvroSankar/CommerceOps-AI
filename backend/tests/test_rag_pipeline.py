
import pytest
from app.rag.evidence import EvidenceAssessmentError
from app.rag import pipeline


class FakeLLM:

    def __init__(self, response="Generated grounded answer."):
        self.called = False
        self.system_prompt = None
        self.user_prompt = None
        self.response = response

    def generate(self, system_prompt, user_prompt):
        self.called = True
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return self.response


@pytest.fixture
def sample_results():

    return [
        {
            "source": "policies/shipping_policy.txt",
            "section": "2. Delivery Time",
            "chunk_index": 1,
            "content": "Delivery outside Dhaka takes 3-5 business days.",
            "score": 0.7621,
        },
        {
            "source": "operations/customer_faq.txt",
            "section": "Q: Do you deliver outside Dhaka?",
            "chunk_index": 5,
            "content": "Yes, we deliver outside Dhaka.",
            "score": 0.5727,
        },
    ]


@pytest.fixture
def mock_retrieval(monkeypatch, sample_results):

    monkeypatch.setattr(
        pipeline,
        "embed_query",
        lambda question: [0.1, 0.2, 0.3],
    )

    monkeypatch.setattr(
        pipeline,
        "search_chunks",
        lambda connection, vector, k: sample_results,
    )


def supported_assessment(**overrides):
    assessment = {
        "verdict": "sufficient",
        "reason": "The delivery time is explicitly stated.",
        "requirements": [
            {
                "id": "R1",
                "requirement": "Delivery duration outside Dhaka",
                "status": "supported",
                "evidence_quote": "Delivery outside Dhaka takes 3-5 business days.",
            }
        ],
    }
    assessment.update(overrides)
    return assessment


def test_sufficient_evidence_generates_answer(
    monkeypatch,
    mock_retrieval,
    sample_results,
):

    fake_llm = FakeLLM("Delivery takes 3-5 business days.")

    assessment_calls = []

    def fake_assessment(question, results, provider=None):
        assessment_calls.append((question, results, provider))

        return supported_assessment()

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        fake_assessment,
    )

    result = pipeline.generate_answer(
        connection=None,
        question="How long does delivery take outside Dhaka?",
        provider=fake_llm,
    )

    assert fake_llm.called is True
    assert result["answer"] == "Delivery takes 3-5 business days."
    assert len(result["sources"]) == 1

    assert result["sources"][0]["source"] == (
        "policies/shipping_policy.txt"
    )

    assert "3-5 business days" in fake_llm.user_prompt
    assert "Validated requirement-level evidence assessment:" in fake_llm.user_prompt
    assert "[R1] Delivery duration outside Dhaka" in fake_llm.user_prompt
    assert "Status: supported" in fake_llm.user_prompt
    assert "Evidence: Delivery outside Dhaka takes 3-5 business days." in fake_llm.user_prompt
    assert fake_llm.system_prompt == pipeline.SYSTEM_PROMPT

    assert len(assessment_calls) == 1
    assert assessment_calls[0][1] is sample_results


def test_partial_evidence_generates_qualified_answer(
    monkeypatch,
    mock_retrieval,
):

    fake_llm = FakeLLM(
        "Delivery may take longer during severe weather, "
        "but the exact delay duration is not specified."
    )

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: {
            "verdict": "partial",
            "reason": "Delivery availability is stated, but duration is not.",
            "requirements": [
                {
                    "id": "R1",
                    "requirement": "Delivery availability",
                    "status": "supported",
                    "evidence_quote": "Yes, we deliver outside Dhaka.",
                },
                {
                    "id": "R2",
                    "requirement": "Severe-weather delivery duration",
                    "status": "unsupported",
                    "evidence_quote": None,
                },
            ],
        },
    )

    result = pipeline.generate_answer(
        connection=None,
        question="How long will delivery take during severe weather?",
        provider=fake_llm,
    )

    assert fake_llm.called is True
    assert "unspecified" in fake_llm.user_prompt

    assert "what remains unspecified" in fake_llm.user_prompt
    assert "[R1] Delivery availability" in fake_llm.user_prompt
    assert "[R2] Severe-weather delivery duration" in fake_llm.user_prompt
    assert "Status: unsupported" in fake_llm.user_prompt
    assert "Evidence: No supporting quotation." in fake_llm.user_prompt

    assert fake_llm.system_prompt == (
        pipeline.PARTIAL_SYSTEM_PROMPT
    )

    assert len(result["sources"]) == 1



def test_contradicted_requirement_is_explicitly_passed_to_generator(
    monkeypatch,
    mock_retrieval,
):
    fake_llm = FakeLLM("No. We do deliver outside Dhaka.")

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: {
            "verdict": "sufficient",
            "reason": "The FAQ explicitly confirms delivery outside Dhaka.",
            "requirements": [
                {
                    "id": "R1",
                    "requirement": "Delivery is unavailable outside Dhaka",
                    "status": "contradicted",
                    "evidence_quote": "Yes, we deliver outside Dhaka.",
                },
            ],
        },
    )

    result = pipeline.generate_answer(
        connection=None,
        question="Is delivery unavailable outside Dhaka?",
        provider=fake_llm,
    )

    assert fake_llm.called is True
    assert "[R1] Delivery is unavailable outside Dhaka" in fake_llm.user_prompt
    assert "Status: contradicted" in fake_llm.user_prompt
    assert "Evidence: Yes, we deliver outside Dhaka." in fake_llm.user_prompt
    assert "contradicted requirements" in fake_llm.system_prompt
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == "operations/customer_faq.txt"


def test_evaluation_trace_is_hidden_by_default(
    monkeypatch,
    mock_retrieval,
):
    fake_llm = FakeLLM()

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: supported_assessment(),
    )

    result = pipeline.generate_answer(
        connection=None,
        question="How long does delivery take outside Dhaka?",
        provider=fake_llm,
    )

    assert "evaluation_trace" not in result


def test_evaluation_trace_contains_retrieved_context(
    monkeypatch,
    mock_retrieval,
    sample_results,
):
    fake_llm = FakeLLM()

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: supported_assessment(),
    )

    result = pipeline.generate_answer(
        connection=None,
        question="How long does delivery take outside Dhaka?",
        provider=fake_llm,
        include_evaluation_trace=True,
    )

    trace = result["evaluation_trace"]

    assert trace["evidence_verdict"] == "sufficient"
    assert trace["assessment_attempts"] == 1
    assert len(trace["retrieved_context"]) == 2

    first_chunk = trace["retrieved_context"][0]

    assert first_chunk["source"] == (
        "policies/shipping_policy.txt"
    )
    assert first_chunk["section"] == "2. Delivery Time"
    assert "3-5 business days" in first_chunk["content"]
    assert first_chunk["score"] == 0.7621

    assert len(result["sources"]) == 1

QUESTION = "How long does delivery take?"


def test_assessment_retries_once_and_then_succeeds(monkeypatch, mock_retrieval):
    fake_llm = FakeLLM("Delivery takes 3-5 business days.")
    calls = []

    def flaky_assessment(question, results, provider=None):
        calls.append(question)
        if len(calls) == 1:
            raise EvidenceAssessmentError("Invalid assessment.")
        return supported_assessment()

    monkeypatch.setattr(pipeline, "assess_evidence", flaky_assessment)

    result = pipeline.generate_answer(
        connection=None,
        question=QUESTION,
        provider=fake_llm,
        include_evaluation_trace=True,
    )

    assert len(calls) == 2
    assert fake_llm.called is True
    assert result["answer"] == "Delivery takes 3-5 business days."
    assert len(result["sources"]) == 1
    assert result["evaluation_trace"]["evidence_verdict"] == "sufficient"
    assert result["evaluation_trace"]["assessment_attempts"] == 2


def test_assessment_failure_after_retry_abstains(monkeypatch, mock_retrieval):
    fake_llm = FakeLLM()
    calls = []

    def broken_assessment(question, results, provider=None):
        calls.append(question)
        raise EvidenceAssessmentError("Invalid assessment.")

    monkeypatch.setattr(pipeline, "assess_evidence", broken_assessment)

    result = pipeline.generate_answer(
        connection=None,
        question=QUESTION,
        provider=fake_llm,
        include_evaluation_trace=True,
    )

    assert len(calls) == 2
    assert fake_llm.called is False
    assert result["answer"] == pipeline.INSUFFICIENT_EVIDENCE
    assert result["sources"] == []

    trace = result["evaluation_trace"]
    assert trace["evidence_verdict"] == "assessment_error"
    assert trace["assessment_attempts"] == 2
    assert len(trace["retrieved_context"]) == 2


def test_assessment_failure_is_hidden_without_trace(monkeypatch, mock_retrieval):
    def broken_assessment(question, results, provider=None):
        raise EvidenceAssessmentError("Invalid assessment.")

    monkeypatch.setattr(pipeline, "assess_evidence", broken_assessment)

    result = pipeline.generate_answer(
        connection=None,
        question=QUESTION,
        provider=FakeLLM(),
    )

    assert set(result) == {"answer", "sources"}


def test_provider_error_is_not_retried(monkeypatch, mock_retrieval):
    from app.llm.ollama import LLMProviderError

    calls = []

    def unavailable(question, results, provider=None):
        calls.append(question)
        raise LLMProviderError("Ollama unavailable")

    monkeypatch.setattr(pipeline, "assess_evidence", unavailable)

    with pytest.raises(LLMProviderError):
        pipeline.generate_answer(
            connection=None,
            question=QUESTION,
            provider=FakeLLM(),
        )

    assert len(calls) == 1

def test_insufficient_evidence_trace_preserves_context(
    monkeypatch,
    mock_retrieval,
):
    fake_llm = FakeLLM()

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: {
            "verdict": "insufficient",
            "reason": "The retrieved context does not answer the question.",
        },
    )

    result = pipeline.generate_answer(
        connection=None,
        question="Who is the CEO?",
        provider=fake_llm,
        include_evaluation_trace=True,
    )

    assert fake_llm.called is False
    assert result["sources"] == []

    trace = result["evaluation_trace"]

    assert trace["evidence_verdict"] == "insufficient"
    assert len(trace["retrieved_context"]) == 2
    assert trace["retrieved_context"][0]["content"]


def test_insufficient_evidence_returns_fallback(
    monkeypatch,
    mock_retrieval,
):

    fake_llm = FakeLLM()

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: {
            "verdict": "insufficient",
            "reason": "The context contains no weather forecast.",
        },
    )

    result = pipeline.generate_answer(
        connection=None,
        question="What is the weather in Dhaka today?",
        provider=fake_llm,
    )

    assert fake_llm.called is False
    assert result["answer"] == pipeline.INSUFFICIENT_EVIDENCE
    assert result["sources"] == []


def test_low_relevance_skips_evidence_assessment(
    monkeypatch,
):

    fake_llm = FakeLLM()

    weak_results = [
        {
            "source": "operations/customer_faq.txt",
            "section": "Q: How can I track my order?",
            "chunk_index": 0,
            "content": "Track your order using your order ID.",
            "score": 0.2435,
        }
    ]

    monkeypatch.setattr(
        pipeline,
        "embed_query",
        lambda question: [0.1, 0.2, 0.3],
    )

    monkeypatch.setattr(
        pipeline,
        "search_chunks",
        lambda connection, vector, k: weak_results,
    )

    def unexpected_assessment(*args, **kwargs):
        pytest.fail("Evidence assessment should not run.")

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        unexpected_assessment,
    )

    result = pipeline.generate_answer(
        connection=None,
        question="What is your office address?",
        provider=fake_llm,
    )

    assert fake_llm.called is False
    assert result["answer"] == pipeline.INSUFFICIENT_EVIDENCE
    assert result["sources"] == []


def test_empty_retrieval_returns_fallback(monkeypatch):

    fake_llm = FakeLLM()

    monkeypatch.setattr(
        pipeline,
        "embed_query",
        lambda question: [0.1, 0.2, 0.3],
    )

    monkeypatch.setattr(
        pipeline,
        "search_chunks",
        lambda connection, vector, k: [],
    )

    def unexpected_assessment(*args, **kwargs):
        pytest.fail("Evidence assessment should not run.")

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        unexpected_assessment,
    )

    result = pipeline.generate_answer(
        connection=None,
        question="Unknown question",
        provider=fake_llm,
    )

    assert fake_llm.called is False
    assert result["answer"] == pipeline.INSUFFICIENT_EVIDENCE
    assert result["sources"] == []


def test_evidence_provider_is_passed_separately(
    monkeypatch,
    mock_retrieval,
):

    answer_provider = FakeLLM()
    evidence_provider = object()

    received_providers = []

    def fake_assessment(question, results, provider=None):
        received_providers.append(provider)

        return supported_assessment()

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        fake_assessment,
    )

    pipeline.generate_answer(
        connection=None,
        question="How long does delivery take?",
        provider=answer_provider,
        evidence_provider=evidence_provider,
    )

    assert received_providers == [evidence_provider]
    assert answer_provider.called is True



def test_answer_generation_error_propagates(
    monkeypatch,
    mock_retrieval,
):

    class BrokenLLM:

        def generate(self, system_prompt, user_prompt):
            raise RuntimeError("Mock LLM failure")

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: supported_assessment(),
    )

    with pytest.raises(RuntimeError, match="Mock LLM failure"):
        pipeline.generate_answer(
            connection=None,
            question="How long does delivery take?",
            provider=BrokenLLM(),
        )

def test_duplicate_evidence_quotes_keep_all_matching_sources(
    monkeypatch,
    mock_retrieval,
    sample_results,
):
    quote = "Delivery outside Dhaka takes 3-5 business days."
    sample_results[1]["content"] = (
        "Customer information: " + quote
    )

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: supported_assessment(),
    )

    result = pipeline.generate_answer(
        connection=None,
        question="How long does delivery take outside Dhaka?",
        provider=FakeLLM(),
    )

    assert len(result["sources"]) == 2
    assert {
        source["source"] for source in result["sources"]
    } == {
        "policies/shipping_policy.txt",
        "operations/customer_faq.txt",
    }


def test_malformed_assessment_abstains_before_answer_generation(
    monkeypatch,
    mock_retrieval,
):
    fake_llm = FakeLLM()

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        lambda question, results, provider=None: {
            "verdict": "sufficient",
            "reason": "Claims support, but requirements are missing.",
        },
    )

    result = pipeline.generate_answer(
        connection=None,
        question="How long does delivery take outside Dhaka?",
        provider=fake_llm,
        include_evaluation_trace=True,
    )

    assert fake_llm.called is False
    assert result["answer"] == pipeline.INSUFFICIENT_EVIDENCE
    assert result["sources"] == []
    assert result["evaluation_trace"]["evidence_verdict"] == "assessment_error"

def test_v6_assessor_is_selected_when_configured(
    monkeypatch,
    mock_retrieval,
):
    monkeypatch.setenv("RAG_EVIDENCE_ASSESSOR", "v6")

    fake_llm = FakeLLM("Delivery takes 3-5 business days.")
    calls = []

    def fake_v6_assessment(question, results, provider=None):
        calls.append((question, results, provider))
        return {
            "verdict": "sufficient",
            "reason": "The delivery duration is explicitly stated.",
            "requirements": [
                {
                    "id": "R1",
                    "requirement": "Delivery duration outside Dhaka",
                    "status": "supported",
                    "positive_classification": "direct",
                    "positive_evidence_quotes": [
                        "Delivery outside Dhaka takes 3-5 business days."
                    ],
                    "negative_classification": "none",
                    "negative_evidence_quotes": [],
                    "evidence_relationship": "compatible",
                }
            ],
        }

    def unexpected_legacy_assessment(*args, **kwargs):
        pytest.fail("Legacy assessor should not run in V6 mode.")

    monkeypatch.setattr(
        pipeline,
        "assess_evidence_v6",
        fake_v6_assessment,
    )
    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        unexpected_legacy_assessment,
    )

    result = pipeline.generate_answer(
        connection=None,
        question=QUESTION,
        provider=fake_llm,
    )

    assert len(calls) == 1
    assert calls[0][0] == QUESTION
    assert fake_llm.called is True
    assert result["answer"] == "Delivery takes 3-5 business days."
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == (
        "policies/shipping_policy.txt"
    )
    assert "Positive evidence:" in fake_llm.user_prompt
    assert "Negative evidence:" in fake_llm.user_prompt


def test_legacy_assessor_remains_default(
    monkeypatch,
    mock_retrieval,
):
    monkeypatch.delenv("RAG_EVIDENCE_ASSESSOR", raising=False)

    fake_llm = FakeLLM()
    calls = []

    def fake_legacy_assessment(question, results, provider=None):
        calls.append(question)
        return supported_assessment()

    def unexpected_v6_assessment(*args, **kwargs):
        pytest.fail("V6 assessor should not run by default.")

    monkeypatch.setattr(
        pipeline,
        "assess_evidence",
        fake_legacy_assessment,
    )
    monkeypatch.setattr(
        pipeline,
        "assess_evidence_v6",
        unexpected_v6_assessment,
    )

    result = pipeline.generate_answer(
        connection=None,
        question=QUESTION,
        provider=fake_llm,
    )

    assert calls == [QUESTION]
    assert fake_llm.called is True
    assert len(result["sources"]) == 1


def test_invalid_assessor_configuration_abstains_without_llm(
    monkeypatch,
):
    monkeypatch.setenv("RAG_EVIDENCE_ASSESSOR", "unknown")

    fake_llm = FakeLLM()

    def unexpected_embedding(*args, **kwargs):
        pytest.fail("Embedding should not run with invalid configuration.")

    monkeypatch.setattr(
        pipeline,
        "embed_query",
        unexpected_embedding,
    )

    result = pipeline.generate_answer(
        connection=None,
        question=QUESTION,
        provider=fake_llm,
        include_evaluation_trace=True,
    )

    assert fake_llm.called is False
    assert result["answer"] == pipeline.INSUFFICIENT_EVIDENCE
    assert result["sources"] == []
    assert result["evaluation_trace"]["evidence_verdict"] == (
        "invalid_assessor_config"
    )
