
import pytest

from app.rag import pipeline


class FakeLLM:
    def __init__(self):
        self.called = False
        self.system_prompt = None
        self.user_prompt = None

    def generate(self, system_prompt, user_prompt):
        self.called = True
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt
        return "Delivery takes 3-5 business days."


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


def test_relevant_context_generates_answer(
    monkeypatch, sample_results
):
    fake_llm = FakeLLM()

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

    result = pipeline.generate_answer(
        connection=None,
        question="How long does delivery take outside Dhaka?",
        provider=fake_llm,
    )

    assert fake_llm.called is True
    assert result["answer"] == "Delivery takes 3-5 business days."
    assert len(result["sources"]) == 2
    assert result["sources"][0]["source"] == (
        "policies/shipping_policy.txt"
    )
    assert "3-5 business days" in fake_llm.user_prompt


def test_low_relevance_skips_llm(monkeypatch):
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

    result = pipeline.generate_answer(
        connection=None,
        question="Unknown question",
        provider=fake_llm,
    )

    assert fake_llm.called is False
    assert result["answer"] == pipeline.INSUFFICIENT_EVIDENCE
    assert result["sources"] == []


def test_llm_error_propagates(monkeypatch, sample_results):
    class BrokenLLM:
        def generate(self, system_prompt, user_prompt):
            raise RuntimeError("Mock LLM failure")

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

    with pytest.raises(RuntimeError, match="Mock LLM failure"):
        pipeline.generate_answer(
            connection=None,
            question="How long does delivery take?",
            provider=BrokenLLM(),
        )

