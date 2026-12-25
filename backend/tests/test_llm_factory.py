import pytest

from app.llm import factory


def test_factory_defaults_to_ollama(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)

    sentinel = object()
    monkeypatch.setattr(factory, "OllamaProvider", lambda: sentinel)

    assert factory.get_llm_provider() is sentinel


def test_factory_selects_ollama(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    sentinel = object()
    monkeypatch.setattr(factory, "OllamaProvider", lambda: sentinel)

    assert factory.get_llm_provider() is sentinel


def test_factory_selects_cloudflare(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "cloudflare")

    sentinel = object()
    monkeypatch.setattr(factory, "CloudflareProvider", lambda: sentinel)

    assert factory.get_llm_provider() is sentinel


def test_factory_normalizes_provider_name(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "  CLOUDFLARE  ")

    sentinel = object()
    monkeypatch.setattr(factory, "CloudflareProvider", lambda: sentinel)

    assert factory.get_llm_provider() is sentinel


def test_factory_rejects_unknown_provider(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "unknown")

    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        factory.get_llm_provider()
