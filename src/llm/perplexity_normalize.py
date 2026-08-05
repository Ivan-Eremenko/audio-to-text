"""Structured-output wrapper for entity name normalization (Cursor CLI by default)."""

from __future__ import annotations

import json

from src.contracts.perplexity_normalize import (
    EntityNormalizeBatch,
    entity_normalize_batch_json_schema,
)
from src.llm.providers.base import ChatMessage, CompletionResult, LLMProvider
from src.llm.providers.cursor_cli_provider import (
    CursorCliProvider,
    default_cursor_agent_model,
)
from src.llm.structured_output import call_llm_with_so

NORMALIZE_SYSTEM_PROMPT = """\
You normalize spelling and canonical product/system/document names using web facts.

Rules:
- Return exactly the same set of entities (same id count and id values).
- Do not change id, canonical_name, category, or quote.
- Fill perplexity_normalize_entity with the preferred public spelling; if unsure, copy canonical_name.
- Set name_corrected to true iff stripped perplexity_normalize_entity differs from stripped canonical_name (case-sensitive).
- Do not invent new entities; do not change category; do not merge rows in the JSON (one output row per input id).
- Output must match the JSON schema exactly.
- Return only JSON matching the schema; do not read or edit repository files.
"""


def build_normalize_response_format() -> dict:
    schema_payload = entity_normalize_batch_json_schema()
    return {
        "type": "json_schema",
        "json_schema": schema_payload,
    }


def build_normalize_user_prompt(batch: EntityNormalizeBatch) -> str:
    payload = batch.model_dump(mode="json")
    return (
        "Normalize entity names in this JSON. Preserve all immutable fields. "
        "Return only JSON matching the schema; do not read or edit repository files. "
        "Return the full entities array.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def normalize_entity_batch(
    batch: EntityNormalizeBatch,
    *,
    provider: LLMProvider | None = None,
    model: str | None = None,
    temperature: float = 0.0,
    max_tokens: int = 8000,
    allow_repair: bool = True,
) -> tuple[EntityNormalizeBatch, list[CompletionResult]]:
    """
    Call Cursor Agent CLI (or injected provider) and parse EntityNormalizeBatch.

    Fail-closed: if parse/validate fails after optional repair, the exception
    from call_llm_with_so propagates (no DB writes at this layer).
    """
    llm = provider or CursorCliProvider()
    model_id = model or default_cursor_agent_model()
    messages = [
        ChatMessage(role="system", content=NORMALIZE_SYSTEM_PROMPT),
        ChatMessage(role="user", content=build_normalize_user_prompt(batch)),
    ]
    return call_llm_with_so(
        llm,
        model=model_id,
        messages=messages,
        schema_model=EntityNormalizeBatch,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=build_normalize_response_format(),
        allow_repair=allow_repair,
    )
