import json

import pytest

from app.llm import cloudflare
from app.llm.ollama import LLMProviderError


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps(self.body).encode("utf-8")


def make_provider():
    return cloudflare.CloudflareProvider(
        account_id="test-account",
        api_token="test-token",
        model="@cf/test-model",
    )


def test_cloudflare_generation(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = request.headers
        captured["timeout"] = timeout
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse({
            "success": True,
            "result": {"response": "Test response"},
        })

    monkeypatch.setattr(cloudflare, "urlopen", fake_urlopen)

    result = make_provider().generate(
        system_prompt="System",
        user_prompt="Question",
    )

    assert result == "Test response"
    assert captured["url"].endswith(
        "/accounts/test-account/ai/run/@cf/test-model"
    )
    assert captured["headers"]["Authorization"] == "Bearer test-token"
    assert captured["headers"]["Content-type"] == "application/json"
    assert captured["timeout"] == 120
    assert captured["payload"]["messages"] == [
        {"role": "system", "content": "System"},
        {"role": "user", "content": "Question"},
    ]
    assert captured["payload"]["max_tokens"] == 2048
    assert captured["payload"]["temperature"] == 0
    assert "response_format" not in captured["payload"]


def test_cloudflare_json_response_format(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse({
            "success": True,
            "result": {"response": '{"ok": true}'},
        })

    monkeypatch.setattr(cloudflare, "urlopen", fake_urlopen)

    result = make_provider().generate(
        system_prompt="System",
        user_prompt="Question",
        response_format="json",
    )

    assert result == '{"ok": true}'
    assert captured["payload"]["response_format"] == {
        "type": "json_object"
    }
    assert captured["payload"]["max_tokens"] == 2048
    assert captured["payload"]["temperature"] == 0


def test_cloudflare_json_structured_object_response(monkeypatch):
    structured = {
        "requirements": [
            {
                "id": "R1",
                "requirement": "Delivery duration outside Dhaka",
            }
        ]
    }

    monkeypatch.setattr(
        cloudflare,
        "urlopen",
        lambda request, timeout: FakeResponse({
            "success": True,
            "result": {"response": structured},
        }),
    )

    result = make_provider().generate(
        system_prompt="System",
        user_prompt="Question",
        response_format="json",
    )

    assert json.loads(result) == structured


def test_cloudflare_rejects_unsupported_format():
    with pytest.raises(ValueError, match="Unsupported response format"):
        make_provider().generate("System", "Question", "xml")


def test_cloudflare_requires_credentials(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)

    with pytest.raises(LLMProviderError, match="must be configured"):
        cloudflare.CloudflareProvider()


@pytest.mark.parametrize(
    "body",
    [
        {"success": False, "errors": ["failure"]},
        {"success": True, "result": {"response": ""}},
        {"success": True, "result": {"response": "   "}},
        {"success": True, "result": {"response": None}},
    ],
)
def test_cloudflare_rejects_unsuccessful_or_empty_responses(
    monkeypatch, body
):
    monkeypatch.setattr(
        cloudflare,
        "urlopen",
        lambda request, timeout: FakeResponse(body),
    )

    with pytest.raises(LLMProviderError):
        make_provider().generate("System", "Question")


def test_cloudflare_rejects_invalid_json(monkeypatch):
    class InvalidResponse(FakeResponse):
        def read(self):
            return b"not-json"

    monkeypatch.setattr(
        cloudflare,
        "urlopen",
        lambda request, timeout: InvalidResponse({}),
    )

    with pytest.raises(LLMProviderError, match="Invalid response"):
        make_provider().generate("System", "Question")

from urllib.error import HTTPError, URLError


@pytest.mark.parametrize(
    "error, message",
    [
        (
            HTTPError("https://example.com", 401, "Unauthorized", {}, None),
            "Cloudflare HTTP error: 401",
        ),
        (
            URLError("connection failed"),
            "Cannot connect to Cloudflare Workers AI",
        ),
        (
            TimeoutError("request timed out"),
            "Cloudflare request timed out",
        ),
    ],
)
def test_cloudflare_maps_network_errors(monkeypatch, error, message):
    def raise_error(request, timeout):
        raise error

    monkeypatch.setattr(cloudflare, "urlopen", raise_error)

    with pytest.raises(LLMProviderError, match=message):
        make_provider().generate("System", "Question")


def test_cloudflare_sends_json_schema(monkeypatch):
    captured = {}
    schema = {"type": "object"}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse({"success": True, "result": {"response": "{}"}})

    monkeypatch.setattr(cloudflare, "urlopen", fake_urlopen)

    make_provider().generate("System", "Question", "json", json_schema=schema)

    assert captured["payload"]["response_format"] == {
        "type": "json_schema",
        "json_schema": schema,
    }
