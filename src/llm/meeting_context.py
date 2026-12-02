"""Structured-output wrapper for MeetingSummary (meeting context) via the local LLM."""

from __future__ import annotations

import json
import os
from typing import Any

from src.contracts.meeting_context import (
    MEETING_CONTEXT_PROMPT_VERSION,
    MeetingContextChunk,
    MeetingContextDocument,
    MeetingContextReduceDocument,
    MeetingContextTurn,
    materialize_meeting_context_document,
    meeting_context_chunk_json_schema,
    meeting_context_document_json_schema,
)
from src.llm.providers.base import ChatMessage, CompletionResult, LLMProvider
from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider
from src.llm.structured_output import call_llm_with_so

MEETING_CONTEXT_MAP_SYSTEM_PROMPT = """\
/no_think
You write a compact meeting-chunk context from speaker turns.
Do not use extended reasoning; reply with JSON only.

Rules:
- Use only facts grounded in the provided turns. Do not invent topics, decisions, or tools.
- Write purpose_fragments, workstream names and descriptions, and other natural-language fields in the same language as the source turns. Do not translate. Keep product, tool, and proper names as spoken.
- purpose_fragments: local statements of what this chunk is about (work, not tools).
- workstreams: evidence-backed streams of work in this chunk (name + short description).
- incidental_terms: tools, files, or systems mentioned in passing that are NOT themselves a workstream.
- central_domain_terms: domain nouns that ARE the work (procurement, reporting, agent pipeline), not incidental utilities.
- A tool name (for example Excel, JSON, 1C) is incidental unless the chunk's work is about that tool as a planned system of record or product.
- Do not change chunk_id.
- source_turn_ids: subset of the input turn ids you used. If unsure, return all input turn ids.
- Output must match the JSON schema exactly. Return only JSON; no markdown or commentary.
"""

MEETING_CONTEXT_REDUCE_SYSTEM_PROMPT = """\
/no_think
You merge chunk meeting contexts into one meeting overview.
Do not use extended reasoning; reply with JSON only.

Rules:
- Use only the provided chunk contexts. Do not invent facts that no chunk supports.
- Write summary_text, purpose, workstream names and descriptions, and decisions_or_outcomes in the same language as the source chunks (the language of the meeting transcript). Do not translate. Keep product, tool, and proper names as given.
- summary_text: 2 to 4 sentences stating the meeting's purpose and main workstreams.
- purpose: one short paragraph of the meeting's overall aim.
- workstreams: at most 8 merged, evidence-backed streams of work.
- For each workstream, source_chunk_ids: the chunk_id values that support it (for example c0, c3).
- Do not emit source_turn_ids, source_refs, or any UUIDs.
- decisions_or_outcomes: concrete decisions or outcomes, not wishes.
- incidental_terms: tools mentioned in passing (Excel as an export utility, a file format, a scratch sheet). At most 24 items. Each item is one short name, never a concatenated or comma-joined list.
- central_domain_terms: the actual domains of work. Each item is one short name. Do not promote incidental tools into central terms or workstreams.
- If two chunks share a tool name but different work (procurement vs multi-agent export), keep the workstreams distinct and leave the tool incidental unless a chunk has an evidence-backed workstream about that tool.
- Output must match the JSON schema exactly. Return only JSON; no markdown or commentary.
"""


def _qwen_request_body(*, disable_thinking: bool) -> dict[str, Any] | None:
    if not disable_thinking:
        return None
    return {"chat_template_kwargs": {"enable_thinking": False}}


def build_meeting_context_chunk_response_format() -> dict:
    return {
        "type": "json_schema",
        "json_schema": meeting_context_chunk_json_schema(),
    }


def build_meeting_context_document_response_format() -> dict:
    return {
        "type": "json_schema",
        "json_schema": meeting_context_document_json_schema(),
    }


def build_meeting_context_map_user_prompt(
    *,
    chunk_id: str,
    turns: list[MeetingContextTurn],
) -> str:
    payload = {
        "chunk_id": chunk_id,
        "turns": [turn.model_dump(mode="json") for turn in turns],
    }
    return (
        "Extract local purpose fragments, workstreams, incidental vs central terms, "
        "and source_turn_ids from this chunk. Preserve chunk_id. "
        "Write narrative fields in the same language as the turns; do not translate. "
        "Return only JSON.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def chunk_payload_for_reduce(chunk: MeetingContextChunk) -> dict[str, Any]:
    """Strip turn UUIDs from map output before the reduce prompt."""
    payload = chunk.model_dump(mode="json")
    payload.pop("source_turn_ids", None)
    for workstream in payload.get("workstreams") or []:
        if isinstance(workstream, dict):
            workstream.pop("source_turn_ids", None)
    return payload


def build_meeting_context_reduce_user_prompt(chunks: list[MeetingContextChunk]) -> str:
    payload = {"chunks": [chunk_payload_for_reduce(chunk) for chunk in chunks]}
    return (
        "Merge these chunk contexts into one meeting document. "
        "Cite supporting chunks with source_chunk_ids. Do not copy source_turn_ids. "
        "Keep incidental tools out of workstreams unless a chunk has an evidence-backed "
        "workstream about that tool. Write summary_text and other narrative fields in "
        "the same language as the chunks; do not translate. "
        "Return only JSON matching the schema.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def resolve_meeting_context_model(
    *,
    model: str | None = None,
    provider: OpenAICompatibleProvider | None = None,
) -> str:
    """Resolve model id: arg → MEETING_CONTEXT_MODEL → ENTITY_SUMMARY_MODEL → first READY."""
    if model and model.strip():
        return model.strip()
    env_model = (os.getenv("MEETING_CONTEXT_MODEL") or "").strip()
    if env_model:
        return env_model
    fallback = (os.getenv("ENTITY_SUMMARY_MODEL") or "").strip()
    if fallback:
        return fallback
    llm = provider or OpenAICompatibleProvider()
    ready = llm.list_models(ready_only=True)
    if not ready:
        raise RuntimeError(
            "No READY local LLM model found. Load a model or set MEETING_CONTEXT_MODEL."
        )
    return ready[0]


def _resolve_model_id(
    *,
    provider: LLMProvider | None,
    model: str | None,
) -> str:
    if model and model.strip():
        return model.strip()
    if isinstance(provider, OpenAICompatibleProvider) or provider is None:
        return resolve_meeting_context_model(
            model=None,
            provider=provider if isinstance(provider, OpenAICompatibleProvider) else None,
        )
    raise ValueError("model is required when provider is not OpenAICompatibleProvider")


def map_meeting_context_chunk(
    *,
    chunk_id: str,
    turns: list[MeetingContextTurn],
    provider: LLMProvider | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 4000,
    allow_repair: bool = True,
    disable_thinking: bool = True,
) -> tuple[MeetingContextChunk, list[CompletionResult]]:
    if not turns:
        raise ValueError("turns must be non-empty")
    llm = provider or OpenAICompatibleProvider()
    model_id = _resolve_model_id(provider=llm, model=model)
    messages = [
        ChatMessage(role="system", content=MEETING_CONTEXT_MAP_SYSTEM_PROMPT),
        ChatMessage(
            role="user",
            content=build_meeting_context_map_user_prompt(chunk_id=chunk_id, turns=turns),
        ),
    ]
    return call_llm_with_so(
        llm,
        model=model_id,
        messages=messages,
        schema_model=MeetingContextChunk,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=build_meeting_context_chunk_response_format(),
        extra_body=_qwen_request_body(disable_thinking=disable_thinking),
        allow_repair=allow_repair,
    )


def reduce_meeting_context(
    chunks: list[MeetingContextChunk],
    *,
    provider: LLMProvider | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 8000,
    allow_repair: bool = True,
    disable_thinking: bool = True,
) -> tuple[MeetingContextDocument, list[CompletionResult]]:
    if not chunks:
        raise ValueError("chunks must be non-empty")
    llm = provider or OpenAICompatibleProvider()
    model_id = _resolve_model_id(provider=llm, model=model)
    messages = [
        ChatMessage(role="system", content=MEETING_CONTEXT_REDUCE_SYSTEM_PROMPT),
        ChatMessage(role="user", content=build_meeting_context_reduce_user_prompt(chunks)),
    ]
    reduced, completions = call_llm_with_so(
        llm,
        model=model_id,
        messages=messages,
        schema_model=MeetingContextReduceDocument,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=build_meeting_context_document_response_format(),
        extra_body=_qwen_request_body(disable_thinking=disable_thinking),
        allow_repair=allow_repair,
    )
    return materialize_meeting_context_document(reduced, chunks), completions


PROMPT_VERSION = MEETING_CONTEXT_PROMPT_VERSION
