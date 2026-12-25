
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.llm.ollama import LLMProviderError
from app.rag.evidence import EvidenceAssessmentError
from app.rbac import sign_demo_token


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("ENABLE_CHAT", "true")
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")
    token = sign_demo_token("support_agent")
    return TestClient(app, headers={"X-API-Key": "test-api-key", "X-Demo-Token": token})


class FakeConnection:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def test_chat_success(monkeypatch, client):
    def fake_generate_answer(connection, question, k, **kwargs):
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
    def fake_generate_answer(connection, question, k, **kwargs):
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
    def fake_generate_answer(connection, question, k, **kwargs):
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
    def fake_generate_answer(connection, question, k, **kwargs):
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

# RBAC API authorization regression tests

def test_rbac_me_defaults_to_viewer_without_demo_token(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.delenv("DEMO_TOKEN_SECRET", raising=False)

    client = TestClient(
        app,
        headers={"X-API-Key": "test-api-key"},
    )

    response = client.get("/rbac/me")

    assert response.status_code == 200
    body = response.json()
    assert body["role"] == "viewer"
    assert body["permissions"] == ["documents:search"]
    assert body["allowed_visibility"] == ["public"]
    assert body["is_demo"] is True


def test_viewer_cannot_use_chat(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("ENABLE_CHAT", "true")
    monkeypatch.setenv(
        "DEMO_TOKEN_SECRET",
        "test-demo-secret-at-least-32-bytes",
    )

    viewer_token = sign_demo_token("viewer")
    client = TestClient(
        app,
        headers={
            "X-API-Key": "test-api-key",
            "X-Demo-Token": viewer_token,
        },
    )

    response = client.post(
        "/chat",
        json={"question": "What is the delivery policy?"},
    )

    assert response.status_code == 403


def test_rbac_check_does_not_call_database_or_llm(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv(
        "DEMO_TOKEN_SECRET",
        "test-demo-secret-at-least-32-bytes",
    )

    token = sign_demo_token("viewer")
    client = TestClient(
        app,
        headers={
            "X-API-Key": "test-api-key",
            "X-Demo-Token": token,
        },
    )

    def unexpected_call(*args, **kwargs):
        pytest.fail("Permission probe must not call database or LLM.")

    monkeypatch.setattr("app.main.psycopg.connect", unexpected_call)
    monkeypatch.setattr("app.main.generate_answer", unexpected_call)

    search_check = client.get(
        "/rbac/check",
        params={"permission": "documents:search"},
    )
    chat_check = client.get(
        "/rbac/check",
        params={"permission": "chat:ask"},
    )

    assert search_check.status_code == 200
    assert search_check.json()["allowed"] is True

    assert chat_check.status_code == 200
    assert chat_check.json()["allowed"] is False


def test_rbac_check_rejects_unknown_permission(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")

    client = TestClient(
        app,
        headers={"X-API-Key": "test-api-key"},
    )

    response = client.get(
        "/rbac/check",
        params={"permission": "system:root"},
    )

    assert response.status_code == 400


VISIBILITY_ROLE_CASES = [
    ("viewer", ("public",)),
    ("support_agent", ("public", "internal")),
    ("analyst", ("public", "internal")),
    ("admin", ("public", "internal", "restricted")),
]


class DocumentsResult:
    def __init__(self, rows):
        self.rows = rows

    def fetchall(self):
        return self.rows


class VisibilityConnection(FakeConnection):
    def __init__(self, rows):
        self.rows = rows
        self.query = None
        self.params = None

    def execute(self, query, params):
        self.query = query
        self.params = params
        allowed = params[0]
        return DocumentsResult([
            row for row in self.rows if row[5] in allowed
        ])


@pytest.mark.parametrize("role,allowed_visibility", VISIBILITY_ROLE_CASES)
def test_documents_endpoint_filters_visibility_by_role(
    monkeypatch, role, allowed_visibility
):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")

    rows = [
        ("public.txt", "text/plain", 1, None, "model", "public"),
        ("internal.txt", "text/plain", 2, None, "model", "internal"),
        ("restricted.txt", "text/plain", 3, None, "model", "restricted"),
    ]

    connection = VisibilityConnection(rows)
    monkeypatch.setattr(
        "app.main.psycopg.connect",
        lambda database_url: connection,
    )

    client = TestClient(app, headers={
        "X-API-Key": "test-api-key",
        "X-Demo-Token": sign_demo_token(role),
    })

    response = client.get("/documents")

    assert response.status_code == 200
    body = response.json()

    assert [
        item["visibility"] for item in body["documents"]
    ] == list(allowed_visibility)

    assert body["total_documents"] == len(allowed_visibility)
    assert body["total_chunks"] == sum(
        row[2] for row in rows if row[5] in allowed_visibility
    )

    assert "WHERE d.visibility = ANY(%s)" in connection.query
    assert connection.params == (list(allowed_visibility),)


@pytest.mark.parametrize("role,allowed_visibility", VISIBILITY_ROLE_CASES)
def test_search_endpoint_passes_role_visibility_to_retrieval(
    monkeypatch, role, allowed_visibility
):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")
    monkeypatch.setattr(
        "app.main.embed_query",
        lambda query: [0.1, 0.2, 0.3],
    )

    calls = []

    def fake_search_chunks(connection, vector, k, **kwargs):
        calls.append({"vector": vector, "k": k, **kwargs})
        return []

    monkeypatch.setattr("app.main.search_chunks", fake_search_chunks)
    monkeypatch.setattr(
        "app.main.psycopg.connect",
        lambda database_url: FakeConnection(),
    )

    client = TestClient(app, headers={
        "X-API-Key": "test-api-key",
        "X-Demo-Token": sign_demo_token(role),
    })

    response = client.get(
        "/search",
        params={"q": "shipping policy", "k": 4},
    )

    assert response.status_code == 200
    assert len(calls) == 1
    assert calls[0]["vector"] == [0.1, 0.2, 0.3]
    assert calls[0]["k"] == 4

    if allowed_visibility == ("public",):
        assert "allowed_visibility" not in calls[0]
    else:
        assert calls[0]["allowed_visibility"] == allowed_visibility


def test_documents_endpoint_rejects_whitespace_demo_token(monkeypatch):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")

    client = TestClient(app, headers={
        "X-API-Key": "test-api-key",
        "X-Demo-Token": "   ",
    })

    response = client.get("/documents")
    assert response.status_code == 401


@pytest.mark.parametrize(
    ("role", "permission", "expected"),
    [
        ("viewer", "documents:search", True),
        ("viewer", "chat:ask", False),
        ("support_agent", "chat:ask", True),
        ("analyst", "analytics:view", True),
        ("admin", "documents:restricted", True),
        ("admin", "documents:manage", True),
    ],
)
def test_rbac_check_role_permission_matrix(
    monkeypatch, role, permission, expected
):
    monkeypatch.setenv("API_KEY", "test-api-key")
    monkeypatch.setenv("DEMO_TOKEN_SECRET", "test-demo-secret-at-least-32-bytes")

    client = TestClient(app, headers={
        "X-API-Key": "test-api-key",
        "X-Demo-Token": sign_demo_token(role),
    })

    response = client.get(
        "/rbac/check",
        params={"permission": permission},
    )

    assert response.status_code == 200
    assert response.json()["allowed"] is expected
