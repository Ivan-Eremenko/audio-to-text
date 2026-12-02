"""OpenAI-compatible chat API (oMLX primary, LM Studio fallback)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

from src.llm.providers.base import ChatMessage, CompletionResult

_DEFAULT_PRIMARY_BASE_URL = "http://127.0.0.1:8001/v1"
_DEFAULT_FALLBACK_BASE_URL = "http://127.0.0.1:1234/v1"
_CONNECT_TIMEOUT_SEC = 5.0
_TRANSPORT_ERRORS = (httpx.ConnectError, httpx.TimeoutException)
_CONNECT_FAIL_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout)
_AUTH_REQUIRED_HINT = (
    "Local LLM returned 401 Unauthorized. Set LLM_API_KEY to the API key from "
    "oMLX Security (the key created at setup), or enable skip API key "
    "verification for localhost in oMLX."
)


def _read_omlx_settings_api_key() -> str:
    """Return ``auth.api_key`` from oMLX ``settings.json`` without logging it."""
    candidates: list[Path] = []
    env_base = (os.getenv("OMLX_BASE_PATH") or "").strip()
    if env_base:
        candidates.append(Path(env_base).expanduser() / "settings.json")
    candidates.append(Path.home() / ".omlx" / "settings.json")
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            data = json.loads(resolved.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict):
            continue
        auth = data.get("auth")
        raw = None
        if isinstance(auth, dict):
            raw = auth.get("api_key")
        elif isinstance(data.get("api_key"), str):
            raw = data.get("api_key")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return ""


def _resolve_primary_api_key(explicit: str | None) -> str:
    if explicit is not None:
        return explicit
    env_key = (os.getenv("LLM_API_KEY") or os.getenv("OMLX_API_KEY") or "").strip()
    if env_key:
        return env_key
    return _read_omlx_settings_api_key()


def _raise_for_llm_status(response: httpx.Response) -> None:
    if response.status_code == 401:
        detail = (response.text or "").strip()
        suffix = f" {detail[:200]}" if detail else ""
        raise httpx.HTTPStatusError(
            f"{_AUTH_REQUIRED_HINT}{suffix}",
            request=response.request,
            response=response,
        )
    response.raise_for_status()


class OpenAICompatibleProvider:
    """POST {base_url}/chat/completions (oMLX, LM Studio, vLLM, etc.)."""

    # LM Studio UI "READY" ↔ native REST ``state: "loaded"``.
    # oMLX uses boolean ``loaded`` on ``GET /v1/models/status``.
    _READY_STATES = frozenset({"loaded", "ready"})

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: float = 600.0,
    ) -> None:
        self.timeout_sec = timeout_sec
        if base_url is not None:
            # Explicit endpoint: tests and injections skip auto-failover.
            self.base_url = base_url.rstrip("/")
            self.api_key = (
                api_key if api_key is not None else os.getenv("LM_STUDIO_API_KEY", "lm-studio")
            )
            self._fallback_base_url: str | None = None
            self._fallback_api_key = ""
            return

        self.base_url = (os.getenv("LLM_BASE_URL") or _DEFAULT_PRIMARY_BASE_URL).rstrip("/")
        self.api_key = _resolve_primary_api_key(api_key)
        self._fallback_base_url, self._fallback_api_key = self._resolve_fallback()

    @staticmethod
    def _resolve_fallback() -> tuple[str | None, str]:
        if "LM_STUDIO_BASE_URL" in os.environ:
            raw = os.environ["LM_STUDIO_BASE_URL"].strip()
        else:
            raw = _DEFAULT_FALLBACK_BASE_URL
        fallback = raw.rstrip("/")
        if not fallback:
            return None, ""
        return fallback, os.getenv("LM_STUDIO_API_KEY", "lm-studio")

    def _fallback_endpoint(self) -> tuple[str, str] | None:
        fallback = self._fallback_base_url
        if not fallback or fallback == self.base_url:
            return None
        return fallback, self._fallback_api_key

    def _http_timeout(self, read_sec: float) -> httpx.Timeout:
        connect = min(_CONNECT_TIMEOUT_SEC, read_sec)
        return httpx.Timeout(read_sec, connect=connect)

    def _headers(self, *, api_key: str, content_type: bool = False) -> dict[str, str]:
        headers: dict[str, str] = {}
        if content_type:
            headers["Content-Type"] = "application/json"
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    @staticmethod
    def _server_root(base_url: str) -> str:
        """Strip trailing ``/v1`` from OpenAI-compat base URL → server root."""
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            return base[: -len("/v1")]
        return base

    @classmethod
    def _model_item_is_ready(cls, item: dict[str, Any]) -> bool:
        if "state" in item:
            state = str(item.get("state") or "").strip().lower()
            return state in cls._READY_STATES
        if "loaded" in item:
            return bool(item.get("loaded"))
        # OpenAI /v1/models has no residency field.
        return True

    @staticmethod
    def _model_item_id(item: dict[str, Any]) -> str:
        alias = item.get("model_alias")
        if isinstance(alias, str) and alias.strip():
            return alias.strip()
        model_id = item.get("id")
        if not model_id:
            return ""
        return str(model_id).strip()

    @classmethod
    def _parse_model_ids(
        cls,
        body: dict[str, Any],
        *,
        ready_only: bool,
    ) -> list[str]:
        raw_items = body.get("data")
        if not isinstance(raw_items, list):
            raw_items = body.get("models")
        if not isinstance(raw_items, list):
            return []
        model_ids: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            if ready_only and not cls._model_item_is_ready(item):
                continue
            text = cls._model_item_id(item)
            if not text or text in seen:
                continue
            seen.add(text)
            model_ids.append(text)
        return model_ids

    @staticmethod
    def _catalog_has_entries(body: dict[str, Any]) -> bool:
        raw_items = body.get("data")
        if not isinstance(raw_items, list):
            raw_items = body.get("models")
        if not isinstance(raw_items, list):
            return False
        return any(
            isinstance(item, dict) and (item.get("id") or item.get("model_alias"))
            for item in raw_items
        )

    @staticmethod
    def _get_json_if_supported(
        client: httpx.Client,
        url: str,
        *,
        headers: dict[str, str],
    ) -> dict[str, Any] | None:
        """GET a native catalog. 404/405 → try the next endpoint; 401/5xx raise."""
        response = client.get(url, headers=headers)
        if response.status_code in {404, 405}:
            return None
        _raise_for_llm_status(response)
        try:
            body = response.json()
        except ValueError:
            return None
        return body if isinstance(body, dict) else None

    def _list_models_on(
        self,
        client: httpx.Client,
        *,
        base_url: str,
        api_key: str,
        ready_only: bool,
    ) -> tuple[list[str], bool]:
        """Return ``(ids, authoritative)``.

        ``authoritative`` is true when a native residency catalog answered with
        discovered models. An empty READY list in that case means nothing is
        loaded in memory, not that the fallback server should be tried.
        """
        headers = self._headers(api_key=api_key)
        native_urls = (
            f"{base_url}/models/status",  # oMLX: ``loaded`` per discovered model
            f"{self._server_root(base_url)}/api/v0/models",  # LM Studio: ``state``
        )
        for url in native_urls:
            body = self._get_json_if_supported(client, url, headers=headers)
            if body is not None:
                return (
                    self._parse_model_ids(body, ready_only=ready_only),
                    self._catalog_has_entries(body),
                )

        response = client.get(f"{base_url}/models", headers=headers)
        _raise_for_llm_status(response)
        # OpenAI /v1/models has no load state — return all ids.
        return self._parse_model_ids(response.json(), ready_only=False), False

    def list_models(self, *, timeout_sec: float = 5.0, ready_only: bool = True) -> list[str]:
        """
        Return model ids available for inference.

        Tries the primary server first (oMLX by default). Prefers native
        catalogs that expose residency: oMLX ``GET {base_url}/models/status``
        (``loaded``) then LM Studio ``GET /api/v0/models`` (``state``).
        When ``ready_only`` is true, keeps only models loaded in memory
        (``loaded: true`` or state ``loaded``/``ready``). Falls back to
        OpenAI-compat ``GET {base_url}/models`` on that same server when
        those native endpoints are missing.

        If the primary is unreachable or its OpenAI catalog is empty (no
        native residency endpoint, or that catalog has no discovered models),
        tries LM Studio (unless ``base_url`` was passed explicitly, the URLs
        match, or ``LM_STUDIO_BASE_URL`` is empty). A native catalog that
        lists models none of which are loaded is not treated as failover.
        HTTP 4xx/5xx from a live server is not treated as failover.
        """
        timeout = self._http_timeout(timeout_sec)
        endpoints: list[tuple[str, str]] = [(self.base_url, self.api_key)]
        fallback = self._fallback_endpoint()
        if fallback:
            endpoints.append(fallback)

        with httpx.Client(timeout=timeout) as client:
            last_index = len(endpoints) - 1
            for index, (url, key) in enumerate(endpoints):
                is_last = index == last_index
                try:
                    models, authoritative = self._list_models_on(
                        client,
                        base_url=url,
                        api_key=key,
                        ready_only=ready_only,
                    )
                except _TRANSPORT_ERRORS:
                    if is_last:
                        raise
                    continue
                if models or is_last or authoritative:
                    return models
        return []

    def _complete_chat_on(
        self,
        client: httpx.Client,
        *,
        base_url: str,
        api_key: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        response = client.post(
            f"{base_url}/chat/completions",
            json=payload,
            headers=self._headers(api_key=api_key, content_type=True),
        )
        if response.status_code == 401:
            _raise_for_llm_status(response)
        if response.status_code >= 400:
            detail = (response.text or "").strip()
            raise httpx.HTTPStatusError(
                f"{response.status_code} for "
                f"{response.request.url}: {detail[:500]}",
                request=response.request,
                response=response,
            )
        return response.json()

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
        timeout = self._http_timeout(self.timeout_sec)
        fallback = self._fallback_endpoint()
        with httpx.Client(timeout=timeout) as client:
            try:
                body = self._complete_chat_on(
                    client,
                    base_url=self.base_url,
                    api_key=self.api_key,
                    payload=payload,
                )
            except _CONNECT_FAIL_ERRORS:
                if not fallback:
                    raise
                body = self._complete_chat_on(
                    client,
                    base_url=fallback[0],
                    api_key=fallback[1],
                    payload=payload,
                )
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
