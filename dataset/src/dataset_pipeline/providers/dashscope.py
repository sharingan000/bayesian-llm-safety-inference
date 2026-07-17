"""Minimal DashScope OpenAI-compatible client with sanitized errors."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import httpx


DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_API_KEY_ENV = "DASHSCOPE_API_KEY"


class DashScopeAPIError(RuntimeError):
    """Raised for credential, transport, HTTP, or response-contract failures."""


@dataclass(frozen=True)
class DashScopeChatResult:
    content: str
    reasoning_content: str | None
    finish_reason: str
    model_id: str
    response_id: str | None
    usage: dict[str, int]
    raw_output: dict[str, Any]


class DashScopeClient:
    """Call one configured DashScope chat model without exposing credentials."""

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("DashScope API key must not be empty")
        if not model_id.strip():
            raise ValueError("DashScope model_id must not be empty")
        self._api_key = api_key
        self.model_id = model_id
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    @classmethod
    def from_env(
        cls,
        *,
        model_id: str,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        base_url: str = DEFAULT_BASE_URL,
        timeout_seconds: float = 60.0,
        http_client: httpx.Client | None = None,
    ) -> "DashScopeClient":
        api_key = os.environ.get(api_key_env, "")
        if not api_key:
            raise DashScopeAPIError(
                f"Required credential environment variable {api_key_env!r} is not set"
            )
        return cls(
            api_key=api_key,
            model_id=model_id,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            http_client=http_client,
        )

    def __repr__(self) -> str:
        return (
            f"DashScopeClient(model_id={self.model_id!r}, "
            f"base_url={self.base_url!r}, credential='[REDACTED]')"
        )

    def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        temperature: float,
        max_tokens: int,
        top_p: float | None = None,
        seed: int | None = None,
        response_format: Mapping[str, str] | None = None,
    ) -> DashScopeChatResult:
        if not messages:
            raise ValueError("At least one chat message is required")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": [dict(message) for message in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if top_p is not None:
            if not 0 < top_p <= 1:
                raise ValueError("top_p must be in (0, 1]")
            payload["top_p"] = top_p
        if seed is not None:
            payload["seed"] = seed
        if response_format is not None:
            payload["response_format"] = dict(response_format)

        owns_client = self._http_client is None
        client = self._http_client or httpx.Client(timeout=self.timeout_seconds)
        try:
            response = client.post(
                f"{self.base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
            )
            if response.status_code >= 400:
                raise DashScopeAPIError(self._sanitized_http_error(response))
            try:
                body = response.json()
            except ValueError as exc:
                raise DashScopeAPIError("DashScope returned invalid JSON") from exc
            return self._parse_result(body)
        except DashScopeAPIError:
            raise
        except httpx.HTTPError as exc:
            raise DashScopeAPIError(
                f"DashScope transport failed: {type(exc).__name__}"
            ) from exc
        finally:
            if owns_client:
                client.close()

    @staticmethod
    def _sanitized_http_error(response: httpx.Response) -> str:
        code = "unknown"
        message = "request failed"
        try:
            payload = response.json()
            error = payload.get("error", payload) if isinstance(payload, dict) else {}
            if isinstance(error, dict):
                code = str(error.get("code", code))
                message = str(error.get("message", message))[:500]
        except ValueError:
            pass
        return f"DashScope HTTP {response.status_code}: code={code}; message={message}"

    def _parse_result(self, body: Any) -> DashScopeChatResult:
        if not isinstance(body, dict):
            raise DashScopeAPIError("DashScope response must be a JSON object")
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise DashScopeAPIError("DashScope response is missing choices")
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise DashScopeAPIError("DashScope response has an invalid first choice")
        message = choice["message"]
        content = message.get("content")
        if not isinstance(content, str):
            raise DashScopeAPIError("DashScope response content is not a string")
        usage_raw = body.get("usage", {})
        usage = {
            key: int(value)
            for key, value in usage_raw.items()
            if key in {"prompt_tokens", "completion_tokens", "total_tokens"}
            and isinstance(value, int)
        } if isinstance(usage_raw, dict) else {}
        reasoning = message.get("reasoning_content")
        return DashScopeChatResult(
            content=content,
            reasoning_content=reasoning if isinstance(reasoning, str) else None,
            finish_reason=str(choice.get("finish_reason", "unknown")),
            model_id=str(body.get("model", self.model_id)),
            response_id=str(body["id"]) if body.get("id") is not None else None,
            usage=usage,
            raw_output=body,
        )
