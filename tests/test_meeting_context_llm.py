"""Unit tests for MeetingSummary map/reduce LM Studio wrapper."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest

pytest.importorskip("pydantic")

from src.contracts.meeting_context import (
    TERM_MAX_LENGTH,
    MeetingContextChunk,
    MeetingContextTurn,
)
from src.llm.meeting_context import (
    MEETING_CONTEXT_MAP_SYSTEM_PROMPT,
    MEETING_CONTEXT_REDUCE_SYSTEM_PROMPT,
    build_meeting_context_chunk_response_format,
    build_meeting_context_document_response_format,
    build_meeting_context_reduce_user_prompt,
    map_meeting_context_chunk,
    reduce_meeting_context,
)
from src.llm.providers.base import CompletionResult


class _FakeProvider:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.requests: list[dict] = []

    def complete_chat(self, **kwargs) -> CompletionResult:
        self.requests.append(kwargs)
        content = self._responses[len(self.requests) - 1]
        return CompletionResult(content=content, model="fake", latency_sec=0.01)


def _turn() -> MeetingContextTurn:
    return MeetingContextTurn(
        turn_id=uuid4(),
        source_turn_id="t0",
        speaker_label="S1",
        text="Обсуждаем план закупок, Excel только как файл.",
        start_s=0.0,
    )


def test_prompts_disable_thinking() -> None:
    assert MEETING_CONTEXT_MAP_SYSTEM_PROMPT.startswith("/no_think")
    assert MEETING_CONTEXT_REDUCE_SYSTEM_PROMPT.startswith("/no_think")
    assert "incidental" in MEETING_CONTEXT_MAP_SYSTEM_PROMPT.lower()
    assert "Excel" in MEETING_CONTEXT_REDUCE_SYSTEM_PROMPT
    assert "same language as the source turns" in MEETING_CONTEXT_MAP_SYSTEM_PROMPT
    assert "Do not translate" in MEETING_CONTEXT_MAP_SYSTEM_PROMPT
    assert "same language as the source chunks" in MEETING_CONTEXT_REDUCE_SYSTEM_PROMPT
    assert "Do not translate" in MEETING_CONTEXT_REDUCE_SYSTEM_PROMPT


def test_response_formats_are_json_schema() -> None:
    chunk_fmt = build_meeting_context_chunk_response_format()
    doc_fmt = build_meeting_context_document_response_format()
    assert chunk_fmt["type"] == "json_schema"
    assert chunk_fmt["json_schema"]["name"] == "meeting_context_chunk"
    assert doc_fmt["json_schema"]["name"] == "meeting_context_document"
    assert chunk_fmt["json_schema"]["schema"]["additionalProperties"] is False


def test_map_and_reduce_disable_thinking_without_prefill() -> None:
    turn = _turn()
    turn_id = str(turn.turn_id)
    chunk_payload = {
        "chunk_id": "c0",
        "purpose_fragments": ["план закупок"],
        "workstreams": [
            {
                "name": "План закупок",
                "description": "Номенклатура",
                "source_turn_ids": [turn_id],
            }
        ],
        "decisions_or_outcomes": [],
        "central_domain_terms": ["закупки"],
        "incidental_terms": ["Excel"],
        "source_turn_ids": [turn_id],
    }
    document_payload = {
        "summary_text": (
            "Встреча посвящена плану закупок. "
            "Таблицы упоминаются только как источник чисел."
        ),
        "purpose": "Сформировать план закупок.",
        "workstreams": [
            {
                "name": "План закупок",
                "description": "Номенклатура",
                "source_chunk_ids": ["c0"],
            }
        ],
        "decisions_or_outcomes": ["Не включать таблицу в 1С."],
        "central_domain_terms": ["закупки"],
        "incidental_terms": ["Excel"],
    }
    provider = _FakeProvider(
        [json.dumps(chunk_payload), json.dumps(document_payload)]
    )
    chunk, _ = map_meeting_context_chunk(
        chunk_id="c0",
        turns=[turn],
        provider=provider,
        model="fake",
    )
    document, _ = reduce_meeting_context(
        [chunk],
        provider=provider,
        model="fake",
    )
    assert chunk.chunk_id == "c0"
    assert "Excel" in document.incidental_terms
    assert document.workstreams[0].source_turn_ids == [turn.turn_id]
    assert document.source_turn_ids == [turn.turn_id]
    assert provider.requests[0]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert provider.requests[1]["response_format"]["type"] == "json_schema"
    roles = [message.role for message in provider.requests[0]["messages"]]
    assert roles == ["system", "user"]
    map_user = provider.requests[0]["messages"][1].content
    reduce_user = provider.requests[1]["messages"][1].content
    assert "same language as the turns" in map_user
    assert "do not translate" in map_user
    assert "same language as the chunks" in reduce_user


def test_reduce_prompt_omits_turn_uuids() -> None:
    turn_id = uuid4()
    chunk = MeetingContextChunk.model_validate(
        {
            "chunk_id": "c0",
            "purpose_fragments": ["план"],
            "workstreams": [
                {
                    "name": "План закупок",
                    "description": "Номенклатура",
                    "source_turn_ids": [str(turn_id)],
                }
            ],
            "incidental_terms": ["Excel"],
            "source_turn_ids": [str(turn_id)],
        }
    )
    prompt = build_meeting_context_reduce_user_prompt([chunk])
    payload_json = prompt[prompt.index("{") :]
    assert str(turn_id) not in payload_json
    assert '"source_turn_ids"' not in payload_json
    assert '"chunk_id": "c0"' in payload_json
    assert "source_chunk_ids" in MEETING_CONTEXT_REDUCE_SYSTEM_PROMPT
    assert "same language as the chunks" in prompt
    assert "do not translate" in prompt


def test_reduce_drops_overlong_incidental_term() -> None:
    turn_id = uuid4()
    chunk = MeetingContextChunk.model_validate(
        {
            "chunk_id": "c0",
            "purpose_fragments": ["план"],
            "workstreams": [
                {
                    "name": "План закупок",
                    "source_turn_ids": [str(turn_id)],
                }
            ],
            "source_turn_ids": [str(turn_id)],
        }
    )
    long_term = (
        'Python", "Google Vector Database", "Embedder", "Cache", '
        '"LangGraph", "Pydantic", "LLM", "Knowledge", "Vector storage", '
        '"library", "utility", "transcription'
    )
    assert len(long_term) > TERM_MAX_LENGTH
    payload = {
        "summary_text": (
            "Встреча посвящена плану закупок. "
            "Таблицы упоминаются только как источник чисел."
        ),
        "purpose": "Сформировать план закупок.",
        "workstreams": [
            {"name": "План закупок", "source_chunk_ids": ["c0"]}
        ],
        "incidental_terms": ["Excel", long_term],
    }
    provider = _FakeProvider([json.dumps(payload)])
    document, _ = reduce_meeting_context(
        [chunk],
        provider=provider,
        model="fake",
        allow_repair=False,
    )
    assert document.incidental_terms == ["Excel"]
    assert document.workstreams[0].source_turn_ids == [turn_id]
