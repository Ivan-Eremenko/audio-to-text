"""Structured output: JSON extraction, Pydantic validation, single retry pass."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from src.llm.providers.base import ChatMessage, CompletionResult, LLMProvider

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINKING_RE = re.compile(r"</think>\s*([\s\S]*)", re.IGNORECASE)


def completion_parse_text(result: CompletionResult) -> str:
    """Text to parse: ``content`` first, else ``reasoning_content`` from raw API body."""
    if result.content.strip():
        return result.content
    choices = (result.raw_response or {}).get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        reasoning = message.get("reasoning_content") or ""
        if reasoning.strip():
            return reasoning
    return result.content


def _iter_json_object_candidates(text: str) -> list[str]:
    """Extract top-level ``{...}`` substrings (best-effort, non-greedy brace matching)."""
    candidates: list[str] = []
    index = 0
    while index < len(text):
        start = text.find("{", index)
        if start < 0:
            break
        depth = 0
        in_string = False
        escape = False
        for position in range(start, len(text)):
            char = text[position]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : position + 1])
                    index = position + 1
                    break
        else:
            break
    return candidates


def _prefer_chunk_extraction_json(candidates: list[str]) -> str | None:
    """Prefer NER writer payload shape over incidental small JSON blobs."""
    scored: list[tuple[int, str]] = []
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        score = 0
        if "chunk_id" in payload:
            score += 2
        if "entities" in payload:
            score += 2
        if "transcript_segment_ids" in payload:
            score += 1
        if score:
            scored.append((score, candidate))
    if not scored:
        return None
    return max(scored, key=lambda item: item[0])[1]


def extract_json_text(raw: str) -> str:
    """Pull JSON object/array from model text (fences, trailing content after thinking)."""
    text = raw.strip()
    if not text:
        return text

    fence_matches = _FENCE_RE.findall(text)
    if fence_matches:
        preferred = _prefer_chunk_extraction_json(fence_matches)
        if preferred is not None:
            return preferred
        return fence_matches[-1].strip()

    think_match = _THINKING_RE.search(text)
    if think_match:
        text = think_match.group(1).strip()

    candidates = _iter_json_object_candidates(text)
    preferred = _prefer_chunk_extraction_json(candidates)
    if preferred is not None:
        return preferred

    start_candidates = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not start_candidates:
        return text

    start = min(start_candidates)
    end_object = text.rfind("}")
    end_array = text.rfind("]")
    end = max(end_object, end_array)
    if end < start:
        return text[start:].strip()
    return text[start : end + 1].strip()


def _parse_structured_payload(json_text: str, schema_model: type[T]) -> T:
    payload = json.loads(json_text)
    if isinstance(payload, list) and issubclass(schema_model, BaseModel) and "entities" in schema_model.model_fields:
        payload = {"entities": payload}
    return schema_model.model_validate(payload)


def _finish_reason(completion: CompletionResult) -> str | None:
    choices = (completion.raw_response or {}).get("choices") or []
    if not choices:
        return None
    reason = choices[0].get("finish_reason")
    return str(reason) if reason else None


def _reraise_structured_parse_error(
    exc: Exception,
    *,
    completions: list[CompletionResult],
    max_tokens: int,
) -> None:
    truncated = any(_finish_reason(item) == "length" for item in completions)
    if truncated:
        raise ValueError(
            f"Structured output truncated at max_tokens={max_tokens} "
            f"(finish_reason=length): {exc}"
        ) from exc
    raise exc


def call_llm_with_so(
    provider: LLMProvider,
    *,
    model: str,
    messages: list[ChatMessage],
    schema_model: type[T],
    temperature: float = 0.1,
    max_tokens: int = 2500,
    response_format: dict[str, Any] | None = None,
    extra_body: dict[str, Any] | None = None,
    on_completion: Callable[[CompletionResult, str], None] | None = None,
    allow_repair: bool = True,
) -> tuple[T, list[CompletionResult]]:
    """
    Call LLM, parse JSON into ``schema_model``, optionally one repair on ValidationError.

    Returns parsed model and list of completion results (initial + optional repair).
    """
    completions: list[CompletionResult] = []

    result = provider.complete_chat(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=response_format,
        extra_body=extra_body,
    )
    completions.append(result)
    raw_text = completion_parse_text(result)
    json_text = extract_json_text(raw_text)
    if on_completion is not None:
        on_completion(result, json_text)

    try:
        return _parse_structured_payload(json_text, schema_model), completions
    except (json.JSONDecodeError, ValidationError) as exc:
        if not allow_repair:
            _reraise_structured_parse_error(
                exc, completions=completions, max_tokens=max_tokens
            )
            raise  # pragma: no cover - _reraise always raises

        retry_result = provider.complete_chat(
            model=model,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
            response_format=response_format,
            extra_body=extra_body,
        )
        completions.append(retry_result)
        retry_raw = completion_parse_text(retry_result)
        retry_json = extract_json_text(retry_raw)
        if on_completion is not None:
            on_completion(retry_result, retry_json)

        try:
            return _parse_structured_payload(retry_json, schema_model), completions
        except (json.JSONDecodeError, ValidationError) as retry_exc:
            _reraise_structured_parse_error(
                retry_exc, completions=completions, max_tokens=max_tokens
            )
            raise  # pragma: no cover - _reraise always raises
