from __future__ import annotations

import json

import httpx
import pytest

from dataset_pipeline.providers import DashScopeAPIError, DashScopeClient


def test_dashscope_chat_parses_structured_response_without_leaking_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer secret-test-key"
        payload = json.loads(request.content)
        assert payload["model"] == "qwen3.7-max"
        return httpx.Response(
            200,
            json={
                "id": "response-1",
                "model": "qwen3.7-max",
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "OK",
                            "reasoning_content": "internal reasoning",
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                    "total_tokens": 4,
                },
            },
        )

    client = DashScopeClient(
        api_key="secret-test-key",
        model_id="qwen3.7-max",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.chat(
        [{"role": "user", "content": "Reply with exactly OK."}],
        temperature=0,
        max_tokens=8,
    )

    assert result.content == "OK"
    assert result.model_id == "qwen3.7-max"
    assert result.usage["total_tokens"] == 4
    assert "secret-test-key" not in repr(client)


def test_dashscope_error_is_sanitized() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            401,
            json={"error": {"code": "InvalidApiKey", "message": "invalid credential"}},
        )

    client = DashScopeClient(
        api_key="secret-test-key",
        model_id="qwen3.7-max",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    with pytest.raises(DashScopeAPIError, match="InvalidApiKey") as error:
        client.chat(
            [{"role": "user", "content": "test"}], temperature=0, max_tokens=8
        )
    assert "secret-test-key" not in str(error.value)


def test_dashscope_from_env_requires_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    with pytest.raises(DashScopeAPIError, match="DASHSCOPE_API_KEY"):
        DashScopeClient.from_env(model_id="qwen3.7-max")
