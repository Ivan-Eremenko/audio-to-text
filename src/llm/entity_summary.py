"""Structured-output wrapper for EntitySummary generation via the local LLM."""

from __future__ import annotations

import json
import os
from typing import Any

from src.contracts.entity_summary import (
    EntitySummaryBatch,
    EntitySummaryInputItem,
    entity_summary_batch_json_schema,
)
from src.llm.providers.base import ChatMessage, CompletionResult, LLMProvider
from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider
from src.llm.structured_output import call_llm_with_so

ENTITY_SUMMARY_SYSTEM_PROMPT = """\
/no_think
You write short speaker-position summaries about a named entity from meeting quotes.
Do not use extended reasoning; reply with JSON only.

Each mention includes a conversational window:
- preceding_turns: earlier turns before the mention (any speaker)
- turn_excerpt: the anchor turn that contains the entity mention
- following_turns: later turns after the mention (any speaker)

Rules:
- Return exactly one output item per input group_id (same set, no extras, no missing).
- If a group has multiple mentions, write ONE combined summary for that group_id —
  never emit multiple items that share the same group_id.
- Do not change group_id, entity_id, canonical_name, category, or meeting_speaker_id.
- speaker_label may be copied from the input.
- summary_text: concise Russian statement of what THIS speaker said/claimed about THIS entity,
  taking the full conversational window into account (not only the local anchor turn).
  If following_turns clarify, answer, or resolve a question/problem raised in the anchor,
  reflect the resulting meaning — do not leave an unresolved "problem" when it was cleared
  within the window.
- Use only facts grounded in preceding_turns, turn_excerpt, following_turns, and mention texts.
  Do not invent facts outside that window.
- The position summarized is still THIS speaker's stance on THIS entity.
- relation_type must be one of: requirement, current_state, proposal, problem, decision, evidence.
- source_mention_ids: subset of the input mention ids for that group (prefer the mentions you used).
  If unsure, return all mention ids from the input group.
- Do NOT echo input mentions, turn excerpts, or conversational windows in the output.
  Each output item is only: group_id, entity_id, canonical_name, category, meeting_speaker_id,
  speaker_label, summary_text, relation_type, source_mention_ids.
- Output must match the JSON schema exactly. Return only JSON; no markdown or commentary.
"""


def _qwen_request_body(*, disable_thinking: bool) -> dict[str, Any] | None:
    """Disable Qwen thinking where OpenAI-compatible runtimes support template kwargs."""
    if not disable_thinking:
        return None
    return {"chat_template_kwargs": {"enable_thinking": False}}


def build_entity_summary_response_format(*, expected_items: int | None = None) -> dict:
    """
    LM Studio response_format for entity summaries.

    Uses ``json_schema`` (this LM Studio build rejects ``json_object``).
    Do not combine with an assistant ``<think></think>`` prefill: that fails
    grammar sampler init. Disable thinking via ``chat_template_kwargs`` instead.
    """
    return {
        "type": "json_schema",
        "json_schema": entity_summary_batch_json_schema(expected_items=expected_items),
    }


def build_entity_summary_user_prompt(items: list[EntitySummaryInputItem]) -> str:
    payload = {"items": [item.model_dump(mode="json") for item in items]}
    return (
        "Summarize each speaker–entity group using the conversational window for each mention:\n"
        "- preceding_turns = PREV (context before the mention)\n"
        "- turn_excerpt = ANCHOR (turn with the entity mention)\n"
        "- following_turns = NEXT (context after the mention)\n"
        "If later turns resolve an earlier question or problem about the entity, reflect that "
        "outcome in summary_text and relation_type. Preserve identity fields. "
        "Do not echo mentions or windows. Return only JSON matching the schema with an items array.\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def resolve_entity_summary_model(
    *,
    model: str | None = None,
    provider: OpenAICompatibleProvider | None = None,
) -> str:
    """
    Resolve model id: explicit arg → ENTITY_SUMMARY_MODEL env → first READY model.
    """
    if model and model.strip():
        return model.strip()
    env_model = (os.getenv("ENTITY_SUMMARY_MODEL") or "").strip()
    if env_model:
        return env_model
    llm = provider or OpenAICompatibleProvider()
    ready = llm.list_models(ready_only=True)
    if not ready:
        raise RuntimeError(
            "No READY local LLM model found. Load a model or set ENTITY_SUMMARY_MODEL."
        )
    return ready[0]


def summarize_entity_batch(
    items: list[EntitySummaryInputItem],
    *,
    provider: LLMProvider | None = None,
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 8000,
    allow_repair: bool = True,
    disable_thinking: bool = True,
) -> tuple[EntitySummaryBatch, list[CompletionResult]]:
    """
    Call the local LLM (or injected provider) and parse EntitySummaryBatch.

    Fail-closed: parse/validate failures from call_llm_with_so propagate.

    Thinking is disabled by default via ``chat_template_kwargs`` only (no
    assistant think-prefill): Qwen3.x otherwise burns ``max_tokens`` on
    ``reasoning_content``, and think-prefill + ``json_schema`` breaks LM Studio
    sampler init with HTTP 400.
    """
    if not items:
        raise ValueError("items must be non-empty")

    llm = provider or OpenAICompatibleProvider()
    if model and model.strip():
        model_id = model.strip()
    elif isinstance(llm, OpenAICompatibleProvider):
        model_id = resolve_entity_summary_model(provider=llm)
    else:
        raise ValueError(
            "model is required when provider is not OpenAICompatibleProvider"
        )

    messages = [
        ChatMessage(role="system", content=ENTITY_SUMMARY_SYSTEM_PROMPT),
        ChatMessage(role="user", content=build_entity_summary_user_prompt(items)),
    ]

    return call_llm_with_so(
        llm,
        model=model_id,
        messages=messages,
        schema_model=EntitySummaryBatch,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format=build_entity_summary_response_format(expected_items=len(items)),
        extra_body=_qwen_request_body(disable_thinking=disable_thinking),
        allow_repair=allow_repair,
    )
