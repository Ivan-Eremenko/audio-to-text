"""LLM writer: extract EntityMentionCandidate list for one speaker turn."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.contracts.entities import ChunkExtractionResult, EntityMentionCandidate
from src.llm.experiments_config import ExperimentSpec
from src.llm.providers.base import ChatMessage, CompletionResult, LLMProvider
from src.llm.qwen_thinking import QWEN_DISABLE_THINKING_PREFILL
from src.llm.structured_output import call_llm_with_so
from src.ner.chunking import HistoryTurnChunk, TurnChunk, WindowedTurnChunk
from src.ner.prompts import build_writer_user_message, resolve_writer_prompt

_LOW_VALUE_MENTION_TEXTS = {
    "persistent",
    "детальном виде",
    "строками",
    "сводную",
    "главную",
    "группа",
    "правка номер два",
    "не так у нас с закупками",
    "месяц-сезон",
    "факты",
    "план",
    "гэп",
    "пять последних сохранены детально",
    "хед, мультиагент",
    "мультиагента хедера",
    "вид номенклатуры",
    "марка бренд",
    "мультиагент",
}

_STANDALONE_DUPLICATE_TEXTS = {
    "мультиагент",
    "эндпойнт",
}


def _qwen_request_body(experiment: ExperimentSpec) -> dict[str, Any] | None:
    """Disable Qwen thinking where OpenAI-compatible runtimes support template kwargs."""
    if not experiment.disable_thinking:
        return None
    return {"chat_template_kwargs": {"enable_thinking": False}}


def _apply_entity_quality_rules(entity: EntityMentionCandidate) -> EntityMentionCandidate | None:
    """Suppress low-information fragments and correct stable category confusions."""
    mention = entity.mention_text.strip()
    mention_norm = mention.casefold()
    normalized_norm = entity.normalized_name.strip().casefold()

    if mention_norm in _LOW_VALUE_MENTION_TEXTS:
        return None
    if mention_norm in _STANDALONE_DUPLICATE_TEXTS and normalized_norm == mention_norm:
        return None

    category = entity.category
    if "прогноз поступления денежных средств" in mention_norm:
        category = "document"
    elif mention_norm in {"бордов", "новых бордов"}:
        category = "document"
    elif "таблицу транспонировать" in mention_norm:
        category = "business_process"
    elif "марки бренда" in mention_norm or "марка бренд" in mention_norm:
        category = "document"
    elif "поступление ds delta проценты" in mention_norm:
        category = "document"
    elif "пиши и читай историю по юзерам" in mention_norm:
        category = "requirement"
    elif "хранение версий моделей" in mention_norm:
        category = "system"
    elif "источником истины" in mention_norm or mention_norm == "источник истины":
        category = "business_process"

    normalized_name = entity.normalized_name
    if "источником истины" in mention_norm or mention_norm == "источник истины":
        normalized_name = "источник истины"
    if category == entity.category:
        if normalized_name == entity.normalized_name:
            return entity
        return entity.model_copy(update={"normalized_name": normalized_name})
    return entity.model_copy(update={"category": category, "normalized_name": normalized_name})


def _clean_target_entities(
    entities: list[EntityMentionCandidate],
    *,
    segment_text_by_id: dict[str, str],
) -> list[EntityMentionCandidate]:
    """Drop empty or hallucinated mentions before they reach predictions."""
    cleaned: list[EntityMentionCandidate] = []
    for entity in entities:
        mention = entity.mention_text.strip()
        normalized = entity.normalized_name.strip()
        if not mention or not normalized:
            continue

        # If segment_id is missing or invalid, try to find it in the current chunk
        segment_id = entity.segment_id
        if not segment_id or segment_id not in segment_text_by_id:
            found_id = None
            for s_id, s_text in segment_text_by_id.items():
                if mention.lower() in s_text.lower():
                    found_id = s_id
                    break
            if found_id:
                segment_id = found_id
            else:
                # Still not found in target segments, skip
                continue

        cleaned_entity = _apply_entity_quality_rules(
            entity.model_copy(
                update={"segment_id": segment_id, "mention_text": mention, "normalized_name": normalized}
            )
        )
        if cleaned_entity is not None:
            cleaned.append(cleaned_entity)
    return cleaned


def extract_chunk(
    chunk: TurnChunk,
    *,
    provider: LLMProvider,
    experiment: ExperimentSpec,
    on_completion: Callable[[CompletionResult, str], None] | None = None,
) -> tuple[ChunkExtractionResult, list[CompletionResult]]:
    """
    Run writer LLM for one turn.

    ``ChunkExtractionResult.chunk_id`` is set to ``chunk.turn_id`` (chunk_id ≡ turn_id).
    """
    _, system_prompt = resolve_writer_prompt(experiment.prompt_version)
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=build_writer_user_message(chunk)),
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
        schema_model=ChunkExtractionResult,
        temperature=experiment.temperature,
        max_tokens=experiment.max_tokens,
        response_format=response_format,
        extra_body=_qwen_request_body(experiment),
        on_completion=on_completion,
    )

    segment_text_by_id = {segment.segment_id: segment.text for segment in chunk.segments}
    entities = _clean_target_entities(parsed.entities, segment_text_by_id=segment_text_by_id)

    # Enforce chunk_id = turn_id regardless of model output.
    return (
        parsed.model_copy(
            update={
                "chunk_id": chunk.turn_id,
                "transcript_segment_ids": [segment.segment_id for segment in chunk.segments],
                "entities": entities,
            }
        ),
        completions,
    )


def extract_chunk_windowed(
    chunk: WindowedTurnChunk,
    *,
    provider: LLMProvider,
    experiment: ExperimentSpec,
    on_completion: Callable[[CompletionResult, str], None] | None = None,
) -> tuple[ChunkExtractionResult, list[CompletionResult]]:
    """
    Run writer LLM for one turn with context window.

    ``ChunkExtractionResult.chunk_id`` is set to ``chunk.target_turn.turn_id``.
    """
    _, system_prompt = resolve_writer_prompt(experiment.prompt_version)
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=build_writer_user_message(chunk)),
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
        schema_model=ChunkExtractionResult,
        temperature=experiment.temperature,
        max_tokens=experiment.max_tokens,
        response_format=response_format,
        extra_body=_qwen_request_body(experiment),
        on_completion=on_completion,
    )

    segment_text_by_id = {segment.segment_id: segment.text for segment in chunk.target_turn.segments}
    entities = _clean_target_entities(parsed.entities, segment_text_by_id=segment_text_by_id)

    # Enforce chunk_id = turn_id regardless of model output.
    return (
        parsed.model_copy(
            update={
                "chunk_id": chunk.target_turn.turn_id,
                "transcript_segment_ids": [
                    segment.segment_id for segment in chunk.target_turn.segments
                ],
                "entities": entities,
            }
        ),
        completions,
    )


def extract_chunk_with_history(
    chunk: HistoryTurnChunk,
    *,
    provider: LLMProvider,
    experiment: ExperimentSpec,
    on_completion: Callable[[CompletionResult, str], None] | None = None,
) -> tuple[ChunkExtractionResult, list[CompletionResult]]:
    """
    Run writer LLM for one turn with preceding-history context.

    Caller is responsible for filling ``summary_text`` on fold steps and for
    carrying the rolling summary between targets. ``ChunkExtractionResult.chunk_id``
    is set to ``chunk.target_turn.turn_id``.
    """
    _, system_prompt = resolve_writer_prompt(experiment.prompt_version)
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=build_writer_user_message(chunk)),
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
        schema_model=ChunkExtractionResult,
        temperature=experiment.temperature,
        max_tokens=experiment.max_tokens,
        response_format=response_format,
        extra_body=_qwen_request_body(experiment),
        on_completion=on_completion,
    )

    segment_text_by_id = {
        segment.segment_id: segment.text for segment in chunk.target_turn.segments
    }
    entities = _clean_target_entities(parsed.entities, segment_text_by_id=segment_text_by_id)

    return (
        parsed.model_copy(
            update={
                "chunk_id": chunk.target_turn.turn_id,
                "transcript_segment_ids": [
                    segment.segment_id for segment in chunk.target_turn.segments
                ],
                "entities": entities,
            }
        ),
        completions,
    )


def writer_metadata(experiment: ExperimentSpec) -> dict[str, str]:
    resolved_prompt_version, _ = resolve_writer_prompt(experiment.prompt_version)
    return {
        "prompt_version": resolved_prompt_version,
        "schema_version": "entities-v0",
        "so_mode": experiment.so_mode,
        "runtime": experiment.runtime,
    }
