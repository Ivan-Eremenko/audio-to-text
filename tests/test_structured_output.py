"""Tests for JSON extraction and structured-output repair."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("pydantic")
pytest.importorskip("yaml")
pytestmark = pytest.mark.ml

from pydantic import BaseModel

from src.contracts.entities import ChunkExtractionResult
from src.llm.providers.base import ChatMessage, CompletionResult
from src.llm.structured_output import (
    call_llm_with_so,
    completion_parse_text,
    extract_json_text,
    salvage_json_object,
)


class _MiniModel(BaseModel):
    value: int


class _FakeProvider:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.requests: list[dict] = []

    def complete_chat(self, **kwargs) -> CompletionResult:
        self.requests.append(kwargs)
        content = self._responses[self.calls]
        self.calls += 1
        return CompletionResult(content=content, model="fake", latency_sec=0.01)


def test_completion_parse_text_falls_back_to_reasoning() -> None:
    result = CompletionResult(
        content="",
        model="qwen",
        latency_sec=0.01,
        raw_response={
            "choices": [
                {
                    "message": {
                        "content": "",
                        "reasoning_content": '{"chunk_id": "t1", "transcript_segment_ids": [], "entities": []}',
                    }
                }
            ]
        },
    )
    assert '"chunk_id"' in completion_parse_text(result)


def test_extract_json_from_markdown_fence() -> None:
    raw = 'Here is output:\n```json\n{"chunk_id": "t1", "transcript_segment_ids": [], "entities": []}\n```'
    text = extract_json_text(raw)
    payload = json.loads(text)
    assert payload["chunk_id"] == "t1"


def test_call_llm_with_so_valid_json() -> None:
    payload = {
        "chunk_id": "turn_x",
        "transcript_segment_ids": ["1"],
        "entities": [
            {
                "segment_id": "1",
                "mention_text": "система",
                "normalized_name": "Система",
                "category": "system",
                "confidence": 0.9,
            }
        ],
    }
    provider = _FakeProvider([json.dumps(payload)])
    result, completions = call_llm_with_so(
        provider,
        model="fake",
        messages=[ChatMessage(role="user", content="x")],
        schema_model=ChunkExtractionResult,
    )
    assert result.chunk_id == "turn_x"
    assert len(result.entities) == 1
    assert len(completions) == 1


def test_call_llm_with_so_retries_original_request_on_validation_error() -> None:
    broken = {"chunk_id": "t", "transcript_segment_ids": [], "entities": [{"confidence": 2.0}]}
    fixed = {
        "chunk_id": "t",
        "transcript_segment_ids": ["1"],
        "entities": [
            {
                "segment_id": "1",
                "mention_text": "акт",
                "normalized_name": "Акт",
                "category": "document",
                "confidence": 0.5,
            }
        ],
    }
    provider = _FakeProvider([json.dumps(broken), json.dumps(fixed)])
    result, completions = call_llm_with_so(
        provider,
        model="fake",
        messages=[ChatMessage(role="user", content="x")],
        schema_model=ChunkExtractionResult,
    )
    assert result.entities[0].category == "document"
    assert len(completions) == 2
    retry_messages = provider.requests[1]["messages"]
    assert retry_messages[-1].role == "user"
    assert "Parser error" in retry_messages[-1].content
    assert retry_messages[-2].role == "assistant"
    assert provider.requests[1]["temperature"] == 0.0


def test_call_llm_with_so_passes_extra_body_on_retry() -> None:
    provider = _FakeProvider(["not json", '{"value": 3}'])
    result, completions = call_llm_with_so(
        provider,
        model="fake",
        messages=[ChatMessage(role="user", content="x")],
        schema_model=_MiniModel,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert result.value == 3
    assert len(completions) == 2
    assert provider.requests[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert provider.requests[1]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "Parser error" in provider.requests[1]["messages"][-1].content


_BROKEN_UNCERTAINTY_NOTES_JSON = """{
  "entities": [
    {
      "mention_text": "график по товаропотоку",
      "normalized_name": "график по товаропотоку",
      "category": "document",
      "confidence": 0.9,
      "needs_human_review": false
    },
    {
      "mention_text": "Одиннадцатке",
      "normalized_name": "Одиннадцатка",
      "category": "system",
      "confidence": 0.85,
      "needs_human_review": false
    },
    {
      "mention_text": "пересчет по стоимости доставки",
      "normalized_name": "пересчет по стоимости доставки",
      "category": "business_process",
      "confidence": 0.8,
      "needs_human_review": false
    },
    {
      "mention_text": "рубль-километр",
      "normalized_name": "рубль-километр",
      "category": "metric",
      "confidence": 0.9,
      "needs_human_review": false
    }
  ],
  "skipped_fragments": [
    "Иваном",
    "пользователей",
    "борт"
  ],
  "uncertainty_notes": [
    "Иваном" is a person name but lacks a surname in the target segment; history mentions Иван Еременко, but the target only says Иван. Skipped to avoid over-extraction of isolated first names without clear business context in the target span.",
    "борт" is likely an ASR error for "борд" (board), but it is a generic term without a specific name in the target segment."
  ]
}"""


def test_salvage_keeps_entities_when_uncertainty_notes_have_raw_quotes() -> None:
    with pytest.raises(json.JSONDecodeError, match="delimiter"):
        json.loads(_BROKEN_UNCERTAINTY_NOTES_JSON)

    salvaged = salvage_json_object(_BROKEN_UNCERTAINTY_NOTES_JSON)
    assert salvaged is not None
    assert len(salvaged["entities"]) == 4
    assert salvaged["skipped_fragments"] == ["Иваном", "пользователей", "борт"]
    assert "uncertainty_notes" not in salvaged


def test_call_llm_with_so_salvages_writer_payload_without_repair() -> None:
    fenced = "```json\n" + _BROKEN_UNCERTAINTY_NOTES_JSON + "\n```"
    provider = _FakeProvider([fenced])
    result, completions = call_llm_with_so(
        provider,
        model="fake",
        messages=[ChatMessage(role="user", content="x")],
        schema_model=ChunkExtractionResult,
    )
    assert len(completions) == 1
    assert provider.calls == 1
    assert [entity.mention_text for entity in result.entities] == [
        "график по товаропотоку",
        "Одиннадцатке",
        "пересчет по стоимости доставки",
        "рубль-километр",
    ]
    assert result.skipped_fragments == ["Иваном", "пользователей", "борт"]
    assert result.uncertainty_notes == []


def test_call_llm_with_so_repair_includes_parse_error() -> None:
    provider = _FakeProvider(["not json", '{"value": 7}'])
    result, completions = call_llm_with_so(
        provider,
        model="fake",
        messages=[
            ChatMessage(role="system", content="sys"),
            ChatMessage(role="user", content="x"),
            ChatMessage(role="assistant", content="<think></think>\n\n"),
        ],
        schema_model=_MiniModel,
    )
    assert result.value == 7
    assert len(completions) == 2
    retry_messages = provider.requests[1]["messages"]
    assert [message.role for message in retry_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert retry_messages[-2].content == "not json"
    assert "Expecting value" in retry_messages[-1].content or "JSON" in retry_messages[-1].content
    assert "not json" in retry_messages[-1].content
