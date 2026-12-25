import os

from app.llm.cloudflare import CloudflareProvider
from app.llm.ollama import OllamaProvider


def get_llm_provider():
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()

    if provider == "ollama":
        return OllamaProvider()

    if provider == "cloudflare":
        return CloudflareProvider()

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {provider}"
    )
