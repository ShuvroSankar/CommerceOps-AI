import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.llm.ollama import LLMProviderError


class CloudflareProvider:
    def __init__(
        self,
        account_id: str | None = None,
        api_token: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        timeout: int = 120,
    ):
        self.account_id = account_id or os.getenv("CLOUDFLARE_ACCOUNT_ID")
        self.api_token = api_token or os.getenv("CLOUDFLARE_API_TOKEN")
        self.model = model or os.getenv(
            "CLOUDFLARE_MODEL",
            "@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        )
        self.base_url = (
            base_url or os.getenv(
                "CLOUDFLARE_BASE_URL",
                "https://" + "api.cloudflare.com/client/v4",
            )
        ).rstrip("/")
        self.timeout = timeout

        if not self.account_id or not self.api_token:
            raise LLMProviderError(
                "Cloudflare account ID and API token must be configured."
            )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        response_format: str | None = None,
    ) -> str:
        if response_format not in {None, "json"}:
            raise ValueError("Unsupported response format.")

        url = (
            f"{self.base_url}/accounts/{self.account_id}"
            f"/ai/run/{self.model}"
        )

        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        if response_format == "json":
            payload["response_format"] = {"type": "json_object"}

        request = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))

            if not result.get("success", False):
                raise LLMProviderError(
                    "Cloudflare returned an unsuccessful response."
                )

            answer = result.get("result", {}).get("response", "")
            if not isinstance(answer, str) or not answer.strip():
                raise LLMProviderError(
                    "Cloudflare returned an empty or invalid response."
                )

            return answer.strip()

        except HTTPError as error:
            raise LLMProviderError(
                f"Cloudflare HTTP error: {error.code}"
            ) from error
        except URLError as error:
            raise LLMProviderError(
                "Cannot connect to Cloudflare Workers AI."
            ) from error
        except TimeoutError as error:
            raise LLMProviderError(
                "Cloudflare request timed out."
            ) from error
        except (json.JSONDecodeError, AttributeError, TypeError) as error:
            raise LLMProviderError(
                "Invalid response received from Cloudflare."
            ) from error
