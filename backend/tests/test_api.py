
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.llm.ollama import LLMProviderError
from app.rag.evidence import EvidenceAssessmentError


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("ENABLE_CHAT", "true")
    return TestClient(app, headers={"X-API-Key": "test-api-key"})


class FakeConnection:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def test_chat_success(monkeypatch, client):
    def fake_generate_answer(connection, question, k):
        assert question == "How long does delivery take outside Dhaka?"
        assert k == 5

        return {
            "answer": "Delivery takes 3-5 business days.",
            "sources": [
                {
                    "source": "policies/shipping_policy.txt",
                    "section": "2. Delivery Time",
                    "chunk_index": 1,
                    "score": 0.76,
                }
            ],
        }

    monkeypatch.setattr(
        "app.main.psycopg.connect",
        lambda database_url: FakeConnection(),
    )
    monkeypatch.setattr(
        "app.main.generate_answer",
        fake_generate_answer,
    )

    response = client.post(
        "/chat",
        json={
            "question": "How long does delivery take outside Dhaka?"
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "question": "How long does delivery take outside Dhaka?",
        "answer": "Delivery takes 3-5 business days.",
        "sources": [
            {
                "source": "policies/shipping_policy.txt",
                "section": "2. Delivery Time",
                "chunk_index": 1,
                "score": 0.76,
            }
        ],
    }


def test_chat_accepts_custom_k(monkeypatch, client):
    def fake_generate_answer(connection, question, k):
        assert k == 3
        return {
            "answer": "Test answer.",
            "sources": [],
        }

    monkeypatch.setattr(
        "app.main.psycopg.connect",
        lambda database_url: FakeConnection(),
    )
    monkeypatch.setattr(
        "app.main.generate_answer",
        fake_generate_answer,
    )

    response = client.post(
        "/chat",
        json={"question": "Test question?", "k": 3},
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Test answer."


def test_chat_rejects_empty_question(client):
    response = client.post(
        "/chat",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_chat_rejects_question_over_1000_characters(client):
    response = client.post(
        "/chat",
        json={"question": "a" * 1001},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("k", [0, 21, -1])
def test_chat_rejects_invalid_k(client, k):
    response = client.post(
        "/chat",
        json={
            "question": "Test question?",
            "k": k,
        },
    )

    assert response.status_code == 422


def test_chat_database_error_returns_503(monkeypatch, client):
    def broken_connection(database_url):
        raise RuntimeError("Database unavailable")

    monkeypatch.setattr(
        "app.main.psycopg.connect",
        broken_connection,
    )

    response = client.post(
        "/chat",
        json={"question": "Test question?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Chat service is currently unavailable."
    assert "Database unavailable" not in response.json()["detail"]


def test_chat_llm_error_returns_503(monkeypatch, client):
    def fake_generate_answer(connection, question, k):
        raise LLMProviderError("Ollama unavailable")

    monkeypatch.setattr(
        "app.main.psycopg.connect",
        lambda database_url: FakeConnection(),
    )
    monkeypatch.setattr(
        "app.main.generate_answer",
        fake_generate_answer,
    )

    response = client.post(
        "/chat",
        json={"question": "Test question?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Language model is currently unavailable."
    assert "Ollama unavailable" not in response.json()["detail"]


def test_chat_evidence_assessment_error_returns_503(
    monkeypatch,
    client,
):
    def fake_generate_answer(connection, question, k):
        raise EvidenceAssessmentError("Invalid assessment")

    monkeypatch.setattr(
        "app.main.psycopg.connect",
        lambda database_url: FakeConnection(),
    )
    monkeypatch.setattr(
        "app.main.generate_answer",
        fake_generate_answer,
    )

    response = client.post(
        "/chat",
        json={"question": "Test question?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Chat service is currently unavailable."
    assert "Invalid assessment" not in response.json()["detail"]

def test_public_health_endpoints_do_not_require_api_key(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("GET", "/health/db", None),
        ("GET", "/documents", None),
        ("GET", "/search?q=test", None),
        ("POST", "/chat", {"question": "Test question?"}),
    ],
)
def test_private_routes_reject_missing_and_invalid_api_keys(
    monkeypatch, method, path, payload
):
    monkeypatch.setenv("API_KEY", "test-api-key")
    client = TestClient(app)

    missing = client.request(method, path, json=payload)
    invalid = client.request(
        method,
        path,
        headers={"X-API-Key": "wrong-key"},
        json=payload,
    )

    assert missing.status_code == 401
    assert invalid.status_code == 401


def test_private_routes_fail_closed_without_configured_api_key(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    client = TestClient(app)

    response = client.get("/documents")

    assert response.status_code == 503
    assert response.json()["detail"] == "API authentication is not configured."


def test_chat_is_disabled_even_with_valid_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("ENABLE_CHAT", "false")
    client = TestClient(app, headers={"X-API-Key": "test-api-key"})

    response = client.post(
        "/chat",
        json={"question": "Test question?"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == "Chat is disabled."
