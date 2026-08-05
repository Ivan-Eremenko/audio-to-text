"""OpenAI-compatible chat API (LM Studio local server)."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from src.llm.providers.base import ChatMessage, CompletionResult


class OpenAICompatibleProvider:
    """POST {base_url}/chat/completions (LM Studio, vLLM, etc.)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 600.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.getenv("LM_STUDIO_API_KEY", "lm-studio")
        self.timeout_sec = timeout_sec

    # LM Studio UI "READY" ↔ native REST ``state: "loaded"``.
    _READY_STATES = frozenset({"loaded", "ready"})

    def _headers(self, *, content_type: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if content_type:
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _server_root(self) -> str:
        """Strip trailing ``/v1`` from OpenAI-compat base URL → server root."""
        base = self.base_url.rstrip("/")
        if base.endswith("/v1"):
            return base[: -len("/v1")]
        return base

    @classmethod
    def _parse_model_ids(
        cls,
        body: dict[str, Any],
        *,
        ready_only: bool,
    ) -> list[str]:
        model_ids: list[str] = []
        seen: set[str] = set()
        for item in body.get("data") or []:
            if not isinstance(item, dict):
                continue
            if ready_only and "state" in item:
                state = str(item.get("state") or "").strip().lower()
                if state not in cls._READY_STATES:
                    continue
            model_id = item.get("id")
            if not model_id:
                continue
            text = str(model_id).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            model_ids.append(text)
        return model_ids

    def list_models(self, *, timeout_sec: float = 5.0, ready_only: bool = True) -> list[str]:
        """
        Return model ids available for inference.

        Prefers LM Studio native ``GET /api/v0/models`` (has ``state``). When
        ``ready_only`` is true, keeps only models with state ``loaded``/``ready``
        (UI badge READY). Falls back to OpenAI-compat ``GET {base_url}/models``
        when the native endpoint is unavailable.
        """
        headers = self._headers()
        with httpx.Client(timeout=timeout_sec) as client:
            native_url = f"{self._server_root()}/api/v0/models"
            native = client.get(native_url, headers=headers)
            if native.status_code < 400:
                return self._parse_model_ids(native.json(), ready_only=ready_only)

            response = client.get(f"{self.base_url}/models", headers=headers)
            response.raise_for_status()
            # OpenAI /v1/models has no load state — return all ids.
            return self._parse_model_ids(response.json(), ready_only=False)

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
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": message.role, "content": message.content} for message in messages],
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
                headers=self._headers(content_type=True),
            )
            if response.status_code >= 400:
                detail = (response.text or "").strip()
                raise httpx.HTTPStatusError(
                    f"{response.status_code} for "
                    f"{response.request.url}: {detail[:500]}",
                    request=response.request,
                    response=response,
                )
            body = response.json()
        latency_sec = time.perf_counter() - started

        choices = body.get("choices") or []
        if not choices:
            raise ValueError("chat/completions returned no choices")
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        # Qwen thinking models may leave content empty and put JSON in reasoning_content.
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
