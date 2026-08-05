"""Deterministic trace payload redaction helpers."""

from __future__ import annotations

from typing import Any, Literal

TraceMode = Literal["debug_full", "debug_redacted", "metrics_only"]

SENSITIVE_KEYS = {
    "text",
    "prompt",
    "completion",
    "raw_output",
    "raw_response",
    "transcript",
    "audio_file",
    "file_path",
    "path",
    "email",
    "phone",
    "api_key",
    "token",
    "secret",
    "password",
}

SAFE_METRICS_KEYS = {
    "model_id",
    "runtime",
    "schema_version",
    "prompt_version",
    "taxonomy_version",
    "candidate_count",
    "chunk_id",
    "segment_count",
    "latency_sec",
    "token_count",
    "status",
    "validation_status",
}

_SENSITIVE_MARKER = "<redacted:text>"
_TRUNC_SUFFIX = "…"


def is_sensitive_key(key: str) -> bool:
    return key.lower() in SENSITIVE_KEYS


def is_safe_metrics_key(key: str) -> bool:
    return key in SAFE_METRICS_KEYS


def _sensitive_string_marker(value: str) -> str:
    return f"<redacted:text chars={len(value)}>"


def redact_string(
    value: str,
    *,
    key: str | None,
    mode: TraceMode,
    max_text_chars: int,
) -> str:
    if mode == "debug_full":
        return value

    if mode == "debug_redacted":
        if key is not None and is_sensitive_key(key):
            return _sensitive_string_marker(value)
        if len(value) > max_text_chars:
            return value[:max_text_chars] + _TRUNC_SUFFIX
        return value

    # metrics_only
    if key is not None and is_sensitive_key(key):
        return _sensitive_string_marker(value)
    if key is not None and is_safe_metrics_key(key):
        if len(value) > max_text_chars:
            return value[:max_text_chars] + _TRUNC_SUFFIX
        return value
    if len(value) > max_text_chars:
        return _sensitive_string_marker(value)
    return _sensitive_string_marker(value)


def _redact_value(
    value: Any,
    *,
    key: str | None,
    mode: TraceMode,
    max_text_chars: int,
) -> Any:
    if (
        key is not None
        and is_sensitive_key(key)
        and isinstance(value, (dict, list, tuple))
        and mode in ("debug_redacted", "metrics_only")
    ):
        return _SENSITIVE_MARKER

    if isinstance(value, dict):
        return {
            item_key: _redact_value(
                item_value,
                key=item_key,
                mode=mode,
                max_text_chars=max_text_chars,
            )
            for item_key, item_value in value.items()
        }

    if isinstance(value, list):
        return [
            _redact_value(item, key=key, mode=mode, max_text_chars=max_text_chars)
            for item in value
        ]

    if isinstance(value, tuple):
        return tuple(
            _redact_value(item, key=key, mode=mode, max_text_chars=max_text_chars)
            for item in value
        )

    if isinstance(value, str):
        return redact_string(value, key=key, mode=mode, max_text_chars=max_text_chars)

    if isinstance(value, (bool, int, float)) or value is None:
        return value

    converted = str(value)
    return redact_string(converted, key=key, mode=mode, max_text_chars=max_text_chars)


def _redact_debug_redacted(
    payload: Any,
    *,
    max_text_chars: int,
) -> Any:
    if isinstance(payload, dict):
        return {
            key: (
                _SENSITIVE_MARKER
                if is_sensitive_key(key)
                and isinstance(value, (dict, list, tuple))
                else _redact_value(
                    value,
                    key=key,
                    mode="debug_redacted",
                    max_text_chars=max_text_chars,
                )
            )
            for key, value in payload.items()
        }

    return _redact_value(
        payload,
        key=None,
        mode="debug_redacted",
        max_text_chars=max_text_chars,
    )


def _redact_metrics_only(
    payload: Any,
    *,
    max_text_chars: int,
) -> Any:
    if isinstance(payload, dict):
        result: dict[str, Any] = {}
        for key, value in payload.items():
            if is_sensitive_key(key):
                if isinstance(value, str):
                    result[key] = _sensitive_string_marker(value)
                elif isinstance(value, (dict, list, tuple)):
                    result[key] = _SENSITIVE_MARKER
                else:
                    result[key] = _redact_value(
                        value,
                        key=key,
                        mode="metrics_only",
                        max_text_chars=max_text_chars,
                    )
            elif is_safe_metrics_key(key):
                result[key] = _redact_value(
                    value,
                    key=key,
                    mode="metrics_only",
                    max_text_chars=max_text_chars,
                )
            else:
                result[key] = _redact_value(
                    value,
                    key=key,
                    mode="metrics_only",
                    max_text_chars=max_text_chars,
                )
        return result

    return _redact_value(
        payload,
        key=None,
        mode="metrics_only",
        max_text_chars=max_text_chars,
    )


def redact_payload(
    payload: Any,
    *,
    mode: TraceMode,
    max_text_chars: int = 2000,
    redact_pii: bool = True,
) -> Any:
    if mode == "debug_full" or not redact_pii:
        return payload

    if mode == "debug_redacted":
        return _redact_debug_redacted(payload, max_text_chars=max_text_chars)

    return _redact_metrics_only(payload, max_text_chars=max_text_chars)
