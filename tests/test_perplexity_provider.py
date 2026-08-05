"""Unit tests for PerplexityProvider (mocked HTTP, no network)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.llm.providers.base import ChatMessage
from src.llm.providers.perplexity_provider import (
    PerplexityConfigError,
    PerplexityProvider,
    default_perplexity_model,
)


def test_empty_api_key_raises_before_http() -> None:
    provider = PerplexityProvider(api_key="")
    with pytest.raises(PerplexityConfigError, match="PERPLEXITY_API_KEY"):
        provider.complete_chat(
            model="sonar",
            messages=[ChatMessage(role="user", content="hi")],
        )


def test_default_model_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PERPLEXITY_MODEL", "sonar-pro")
    assert default_perplexity_model() == "sonar-pro"
    monkeypatch.delenv("PERPLEXITY_MODEL", raising=False)
    assert default_perplexity_model() == "sonar"


def test_complete_chat_posts_chat_completions() -> None:
    body = {
        "model": "sonar",
        "choices": [{"message": {"content": '{"entities":[]}'}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
    }
    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.json.return_value = body

    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client.post.return_value = mock_response

    with patch("src.llm.providers.perplexity_provider.httpx.Client") as client_cls:
        client_cls.return_value = mock_client
        provider = PerplexityProvider(api_key="test-key", timeout_sec=45.0)
        result = provider.complete_chat(
            model="sonar",
            messages=[ChatMessage(role="user", content="normalize")],
            response_format={"type": "json_schema", "json_schema": {"name": "x"}},
        )

    assert result.content == '{"entities":[]}'
    assert result.prompt_tokens == 1
    assert client_cls.call_args.kwargs["timeout"] == 45.0
    call_kwargs = mock_client.post.call_args
    url = call_kwargs.args[0]
    assert url.endswith("/chat/completions")
    assert "/v1/sonar" not in url
    assert call_kwargs.kwargs["headers"]["Authorization"] == "Bearer test-key"
    payload = call_kwargs.kwargs["json"]
    assert payload["model"] == "sonar"
    assert payload["response_format"]["type"] == "json_schema"


def test_http_error_propagates() -> None:
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
        "401",
        request=MagicMock(),
        response=MagicMock(status_code=401),
    )
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client.post.return_value = mock_response

    with patch("src.llm.providers.perplexity_provider.httpx.Client", return_value=mock_client):
        provider = PerplexityProvider(api_key="bad")
        with pytest.raises(httpx.HTTPStatusError):
            provider.complete_chat(
                model="sonar",
                messages=[ChatMessage(role="user", content="x")],
            )
