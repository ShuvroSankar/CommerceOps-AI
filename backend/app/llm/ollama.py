
import json
import os

from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class LLMProviderError(Exception):
    """Raised when the LLM provider cannot generate a response."""


class OllamaProvider:

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 120,
        temperature: float = 0.1,
        seed: int | None = None,
    ):
        self.base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL")
            or ("http" + "://" + "host.docker.internal:11434")
        ).rstrip("/")

        self.model = model or os.getenv(
            "OLLAMA_MODEL",
            "qwen2.5:3b",
        )
        self.timeout = timeout
        self.temperature = temperature
        self.seed = seed

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: str | None = None,
        json_schema: dict | None = None,  # unused: keeps benchmarks unchanged
    ) -> str:

        if response_format not in {None, "json"}:
            raise ValueError("Unsupported response format.")

        url = f"{self.base_url}/api/chat"

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                **({"seed": self.seed} if self.seed is not None else {}),
            },
        }

        if response_format is not None:
            payload["format"] = response_format

        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

            answer = result.get("message", {}).get("content", "").strip()

            if not answer:
                raise LLMProviderError(
                    "Ollama returned an empty response."
                )

            return answer

        except HTTPError as error:
            raise LLMProviderError(
                f"Ollama HTTP error: {error.code}"
            ) from error

        except URLError as error:
            raise LLMProviderError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Check that the Ollama service is running."
            ) from error

        except TimeoutError as error:
            raise LLMProviderError(
                "Ollama request timed out."
            ) from error

        except (json.JSONDecodeError, KeyError) as error:
            raise LLMProviderError(
                "Invalid response received from Ollama."
            ) from error
