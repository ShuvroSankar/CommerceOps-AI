
import json

from app.llm import ollama


class FakeResponse:

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return json.dumps({
            "message": {
                "content": "Test response"
            }
        }).encode("utf-8")


def test_default_generation_options(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(
            request.data.decode("utf-8")
        )
        return FakeResponse()

    monkeypatch.setattr(ollama, "urlopen", fake_urlopen)

    provider = ollama.OllamaProvider()

    result = provider.generate(
        system_prompt="System",
        user_prompt="Question",
    )

    assert result == "Test response"
    assert captured["payload"]["options"] == {
        "temperature": 0.1
    }


def test_custom_generation_options(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(
            request.data.decode("utf-8")
        )
        return FakeResponse()

    monkeypatch.setattr(ollama, "urlopen", fake_urlopen)

    provider = ollama.OllamaProvider(
        temperature=0.0,
        seed=42,
    )

    result = provider.generate(
        system_prompt="System",
        user_prompt="Question",
        response_format="json",
    )

    assert result == "Test response"
    assert captured["payload"]["options"] == {
        "temperature": 0.0,
        "seed": 42,
    }
    assert captured["payload"]["format"] == "json"
