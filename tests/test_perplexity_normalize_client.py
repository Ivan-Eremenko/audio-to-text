"""Unit tests for Perplexity normalize SO wrapper (no network)."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
from pydantic import ValidationError

pytest.importorskip("pydantic")
pytestmark = pytest.mark.ml

from src.contracts.perplexity_normalize import (
    EntityNormalizeBatch,
    seed_normalize_item,
)
from src.llm.perplexity_normalize import (
    NORMALIZE_SYSTEM_PROMPT,
    build_normalize_response_format,
    build_normalize_user_prompt,
    normalize_entity_batch,
)
from src.llm.providers.base import CompletionResult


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


def _seed_batch() -> EntityNormalizeBatch:
    item = seed_normalize_item(
        id=uuid4(),
        canonical_name="LankGraph",
        category="system",
        quote="we use LankGraph",
    )
    return EntityNormalizeBatch(entities=[item])


def test_build_normalize_response_format_shape() -> None:
    fmt = build_normalize_response_format()
    assert fmt["type"] == "json_schema"
    assert "name" in fmt["json_schema"]
    assert "schema" in fmt["json_schema"]
    schema = fmt["json_schema"]["schema"]
    assert schema["required"] == ["entities"]


def test_user_prompt_contains_seed_fields() -> None:
    batch = _seed_batch()
    prompt = build_normalize_user_prompt(batch)
    assert str(batch.entities[0].id) in prompt
    assert "LankGraph" in prompt
    assert "canonical_name" in prompt


def test_system_prompt_has_guardrails() -> None:
    lower = NORMALIZE_SYSTEM_PROMPT.lower()
    assert "do not invent" in lower
    assert "case-sensitive" in lower
    assert "do not change" in lower
    assert "do not read or edit repository files" in lower


def test_normalize_entity_batch_defaults_to_cursor_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _seed_batch()
    item = batch.entities[0]
    response = {
        "entities": [
            {
                "id": str(item.id),
                "canonical_name": item.canonical_name,
                "category": item.category,
                "quote": item.quote,
                "perplexity_normalize_entity": item.canonical_name,
                "name_corrected": False,
            }
        ]
    }
    fake = _FakeProvider([json.dumps(response)])
    created: list[object] = []

    class _TrackingCursor:
        def __init__(self, *args, **kwargs) -> None:
            created.append(self)

        def complete_chat(self, **kwargs):
            return fake.complete_chat(**kwargs)

    monkeypatch.setattr("src.llm.perplexity_normalize.CursorCliProvider", _TrackingCursor)
    monkeypatch.setattr(
        "src.llm.perplexity_normalize.default_cursor_agent_model",
        lambda: "auto",
    )
    parsed, _completions = normalize_entity_batch(batch)
    assert created, "expected CursorCliProvider to be constructed as default"
    assert parsed.entities[0].name_corrected is False


def test_normalize_entity_batch_happy_path() -> None:
    batch = _seed_batch()
    item = batch.entities[0]
    response = {
        "entities": [
            {
                "id": str(item.id),
                "canonical_name": item.canonical_name,
                "category": item.category,
                "quote": item.quote,
                "perplexity_normalize_entity": "LangGraph",
                "name_corrected": True,
            }
        ]
    }
    provider = _FakeProvider([json.dumps(response)])
    parsed, completions = normalize_entity_batch(batch, provider=provider)
    assert len(parsed.entities) == 1
    assert parsed.entities[0].perplexity_normalize_entity == "LangGraph"
    assert parsed.entities[0].name_corrected is True
    assert len(completions) == 1
    assert provider.requests[0]["response_format"]["type"] == "json_schema"
    assert provider.requests[0]["temperature"] == 0.0


def test_normalize_entity_batch_repair_path() -> None:
    batch = _seed_batch()
    item = batch.entities[0]
    fixed = {
        "entities": [
            {
                "id": str(item.id),
                "canonical_name": item.canonical_name,
                "category": item.category,
                "quote": item.quote,
                "perplexity_normalize_entity": item.canonical_name,
                "name_corrected": False,
            }
        ]
    }
    provider = _FakeProvider(["not json at all", json.dumps(fixed)])
    parsed, completions = normalize_entity_batch(batch, provider=provider)
    assert len(completions) == 2
    assert parsed.entities[0].name_corrected is False


def test_normalize_entity_batch_fail_closed_after_repair() -> None:
    batch = _seed_batch()
    provider = _FakeProvider(["broken", "still broken"])
    with pytest.raises((json.JSONDecodeError, ValidationError, ValueError)):
        normalize_entity_batch(batch, provider=provider)
    assert provider.calls == 2
