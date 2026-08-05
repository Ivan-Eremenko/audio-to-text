"""LLM summarizer for older preceding turns used as NER history context."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from src.llm.experiments_config import ExperimentSpec
from src.llm.providers.base import ChatMessage, CompletionResult, LLMProvider
from src.llm.qwen_thinking import QWEN_DISABLE_THINKING_PREFILL
from src.llm.structured_output import call_llm_with_so
from src.ner.chunking import TurnChunk
from src.ner.prompts import (
    HISTORY_SUMMARIZER_COMPRESS_PROMPT,
    HISTORY_SUMMARIZER_SYSTEM_PROMPT,
    build_history_summarizer_user_message,
)

# Hard budget for summary text. Keeps rolling merges from growing without bound
# across long meetings (200+ turns). ~1800 Cyrillic chars ≈ 700–900 tokens.
HISTORY_SUMMARY_MAX_CHARS = 1800
# Output ceiling with headroom for JSON wrapper; content must still fit MAX_CHARS.
DEFAULT_HISTORY_SUMMARY_MAX_TOKENS = 1200


class HistorySummaryResult(BaseModel):
    """Structured LLM output for conversation history compression."""

    summary: str = Field(min_length=1)


def _qwen_request_body(experiment: ExperimentSpec) -> dict[str, Any] | None:
    if not experiment.disable_thinking:
        return None
    return {"chat_template_kwargs": {"enable_thinking": False}}


def _token_limit(_experiment: ExperimentSpec, max_tokens: int | None) -> int:
    if max_tokens is not None:
        return max_tokens
    return DEFAULT_HISTORY_SUMMARY_MAX_TOKENS


def _cap_text(text: str, max_chars: int) -> str:
    """Trim oversized text at a sentence/word boundary when possible."""
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    cut = stripped[:max_chars].rstrip()
    for separator in (". ", "! ", "? ", "; ", ", ", " "):
        index = cut.rfind(separator)
        if index >= max_chars // 2:
            return cut[: index + len(separator)].rstrip()
    return cut


def _is_truncation_error(exc: BaseException) -> bool:
    return "finish_reason=length" in str(exc) or "truncated at max_tokens" in str(exc)


def _call_summary(
    *,
    provider: LLMProvider,
    experiment: ExperimentSpec,
    system_prompt: str,
    user_content: str,
    token_limit: int,
    on_completion: Callable[[CompletionResult, str], None] | None,
) -> tuple[str, list[CompletionResult]]:
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_content),
    ]
    if experiment.disable_thinking:
        messages.append(ChatMessage(role="assistant", content=QWEN_DISABLE_THINKING_PREFILL))

    response_format: dict[str, Any] | None = None
    if experiment.use_json_object_format:
        response_format = {"type": "json_object"}

    parsed, completions = call_llm_with_so(
        provider,
        model=experiment.model_id,
        messages=messages,
        schema_model=HistorySummaryResult,
        temperature=experiment.temperature,
        max_tokens=token_limit,
        response_format=response_format,
        extra_body=_qwen_request_body(experiment),
        on_completion=on_completion,
    )
    return parsed.summary.strip(), completions


def _compress_summary(
    summary: str,
    *,
    provider: LLMProvider,
    experiment: ExperimentSpec,
    token_limit: int,
    max_chars: int,
    on_completion: Callable[[CompletionResult, str], None] | None,
) -> tuple[str, list[CompletionResult]]:
    user = (
        f"Compress the summary below to at most {max_chars} characters.\n"
        "Keep named entities, speakers, decisions. Drop narrative filler.\n"
        'Return JSON only: {"summary": "..."}.\n\n'
        f"{summary}"
    )
    return _call_summary(
        provider=provider,
        experiment=experiment,
        system_prompt=HISTORY_SUMMARIZER_COMPRESS_PROMPT.format(max_chars=max_chars),
        user_content=user,
        token_limit=token_limit,
        on_completion=on_completion,
    )


def summarize_turns(
    turns: list[TurnChunk],
    *,
    provider: LLMProvider,
    experiment: ExperimentSpec,
    previous_summary: str | None = None,
    on_completion: Callable[[CompletionResult, str], None] | None = None,
    max_tokens: int | None = None,
    max_chars: int = HISTORY_SUMMARY_MAX_CHARS,
) -> tuple[str, list[CompletionResult]]:
    """
    Summarize older preceding turns into a short Russian dialogue summary.

    When ``previous_summary`` is set, the model merges it with ``turns`` into an
    updated rolling summary.

    Summary text is hard-capped at ``max_chars`` so rolling merges stay bounded
    on long meetings. Oversized or truncated outputs get one compress retry,
    then a local sentence-boundary clip as last resort.

    Returns ``(summary_text, completions)``.
    """
    if not turns and not (previous_summary and previous_summary.strip()):
        return "", []
    if not turns and previous_summary:
        return _cap_text(previous_summary, max_chars), []

    token_limit = _token_limit(experiment, max_tokens)
    capped_previous = (
        _cap_text(previous_summary, max_chars) if previous_summary else None
    )
    user_content = build_history_summarizer_user_message(
        turns,
        previous_summary=capped_previous,
        max_chars=max_chars,
    )
    system_prompt = HISTORY_SUMMARIZER_SYSTEM_PROMPT.format(max_chars=max_chars)

    completions: list[CompletionResult] = []
    summary: str | None = None

    try:
        summary, first = _call_summary(
            provider=provider,
            experiment=experiment,
            system_prompt=system_prompt,
            user_content=user_content,
            token_limit=token_limit,
            on_completion=on_completion,
        )
        completions.extend(first)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        if not _is_truncation_error(exc):
            raise
        # Fall through to compress-from-inputs below.
        summary = None

    if summary is not None and len(summary) <= max_chars:
        return summary, completions

    # Too long or truncated: one compress pass. Prefer the oversized draft when
    # available; otherwise re-ask from capped previous + new turns with the
    # stricter compress system prompt.
    compress_source = summary
    if compress_source is None:
        parts = []
        if capped_previous:
            parts.append(capped_previous)
        for turn in turns:
            speaker = turn.speaker_label or "Unknown"
            parts.append(f"[{speaker}]: {turn.turn_text}")
        compress_source = "\n".join(parts)

    try:
        compressed, extra = _compress_summary(
            compress_source,
            provider=provider,
            experiment=experiment,
            token_limit=token_limit,
            max_chars=max_chars,
            on_completion=on_completion,
        )
        completions.extend(extra)
        if len(compressed) <= max_chars:
            return compressed, completions
        return _cap_text(compressed, max_chars), completions
    except (json.JSONDecodeError, ValidationError, ValueError):
        if summary:
            return _cap_text(summary, max_chars), completions
        if capped_previous:
            return capped_previous, completions
        raise
