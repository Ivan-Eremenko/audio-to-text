"""Unit tests for EntitySummary LM Studio wrapper (thinking disabled)."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest

pytest.importorskip("pydantic")

from src.contracts.entity_summary import EntitySummaryInputItem, EntitySummaryMentionRef
from src.llm.entity_summary import (
    ENTITY_SUMMARY_SYSTEM_PROMPT,
    build_entity_summary_response_format,
    summarize_entity_batch,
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


def _sample_item() -> EntitySummaryInputItem:
    mention_id = uuid4()
    return EntitySummaryInputItem(
        group_id=uuid4(),
        entity_id=uuid4(),
        canonical_name="SLA",
        category="metric",
        meeting_speaker_id=uuid4(),
        speaker_label="Speaker",
        mentions=[
            EntitySummaryMentionRef(
                mention_id=mention_id,
                mention_text="SLA",
                turn_excerpt="We check SLA daily.",
            )
        ],
    )


def test_system_prompt_disables_thinking() -> None:
    assert ENTITY_SUMMARY_SYSTEM_PROMPT.startswith("/no_think")
    assert "Do not use extended reasoning" in ENTITY_SUMMARY_SYSTEM_PROMPT
    assert "Do NOT echo input mentions" in ENTITY_SUMMARY_SYSTEM_PROMPT


def test_response_format_uses_json_schema() -> None:
    fmt = build_entity_summary_response_format(expected_items=1)
    assert fmt["type"] == "json_schema"
    assert "json_schema" in fmt
    assert fmt["json_schema"]["name"] == "entity_summary_batch"
    items_schema = fmt["json_schema"]["schema"]["properties"]["items"]
    assert items_schema["minItems"] == 1
    assert items_schema["maxItems"] == 1


def test_summarize_entity_batch_disables_thinking_without_prefill() -> None:
    item = _sample_item()
    payload = {
        "items": [
            {
                "group_id": str(item.group_id),
                "entity_id": str(item.entity_id),
                "canonical_name": item.canonical_name,
                "category": item.category,
                "meeting_speaker_id": str(item.meeting_speaker_id),
                "speaker_label": item.speaker_label,
                "summary_text": "Спикер проверяет SLA ежедневно.",
                "relation_type": "current_state",
                "source_mention_ids": [str(item.mentions[0].mention_id)],
            }
        ]
    }
    provider = _FakeProvider([json.dumps(payload)])

    batch, completions = summarize_entity_batch(
        [item],
        provider=provider,
        model="qwen/qwen3.5-9b",
    )

    assert len(batch.items) == 1
    assert len(completions) == 1
    request = provider.requests[0]
    assert request["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert request["response_format"]["type"] == "json_schema"
    items_schema = request["response_format"]["json_schema"]["schema"]["properties"][
        "items"
    ]
    assert items_schema["maxItems"] == 1
    roles = [message.role for message in request["messages"]]
    assert roles == ["system", "user"]


def test_summarize_entity_batch_can_keep_thinking() -> None:
    item = _sample_item()
    payload = {
        "items": [
            {
                "group_id": str(item.group_id),
                "entity_id": str(item.entity_id),
                "canonical_name": item.canonical_name,
                "category": item.category,
                "meeting_speaker_id": str(item.meeting_speaker_id),
                "speaker_label": item.speaker_label,
                "summary_text": "Спикер проверяет SLA ежедневно.",
                "relation_type": "current_state",
                "source_mention_ids": [str(item.mentions[0].mention_id)],
            }
        ]
    }
    provider = _FakeProvider([json.dumps(payload)])

    summarize_entity_batch(
        [item],
        provider=provider,
        model="fake-model",
        disable_thinking=False,
    )

    request = provider.requests[0]
    assert request["extra_body"] is None
    assert [message.role for message in request["messages"]] == ["system", "user"]
