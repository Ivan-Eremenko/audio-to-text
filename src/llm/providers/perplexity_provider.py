"""Perplexity Sonar chat completions (OpenAI-compatible /chat/completions)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from src.llm.providers.base import ChatMessage, CompletionResult


class PerplexityConfigError(ValueError):
    """Raised when PERPLEXITY_API_KEY (or equivalent) is missing."""


def default_perplexity_model() -> str:
    return os.getenv("PERPLEXITY_MODEL", "sonar").strip() or "sonar"


class PerplexityProvider:
    """POST {base_url}/chat/completions with Bearer auth."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float | None = None,
    ) -> None:
        self.api_key = (
            api_key if api_key is not None else os.getenv("PERPLEXITY_API_KEY", "")
        ).strip()
        self.base_url = (
            base_url or os.getenv("PERPLEXITY_BASE_URL", "https://api.perplexity.ai")
        ).rstrip("/")
        self.timeout_sec = float(
            timeout_sec
            if timeout_sec is not None
            else os.getenv("PERPLEXITY_TIMEOUT_SEC", "120")
        )

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def complete_chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float = 0.1,
        max_tokens: int = 2500,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> CompletionResult:
        if not self.api_key:
            raise PerplexityConfigError(
                "PERPLEXITY_API_KEY is required for Perplexity normalize calls"
            )

        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": message.role, "content": message.content} for message in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        started = time.perf_counter()
        with httpx.Client(timeout=self.timeout_sec) as client:
            response = client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers(),
            )
            response.raise_for_status()
            body = response.json()
        latency_sec = time.perf_counter() - started

        choices = body.get("choices") or []
        if not choices:
            raise ValueError("chat/completions returned no choices")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        parseable = content.strip() if content.strip() else reasoning
        usage = body.get("usage") or {}

        return CompletionResult(
            content=parseable,
            model=body.get("model") or model,
            latency_sec=latency_sec,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            raw_response=body,
        )
