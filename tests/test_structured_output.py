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
from src.llm.structured_output import call_llm_with_so, completion_parse_text, extract_json_text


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
    assert provider.requests[1]["messages"] == provider.requests[0]["messages"]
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
