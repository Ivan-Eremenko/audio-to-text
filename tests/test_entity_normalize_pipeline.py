"""Tests for meeting normalize pipeline (mock provider, fail-closed)."""

from __future__ import annotations

import json

import pytest

from apps.analysis.entity_normalize_pipeline import run_meeting_entity_normalize
from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    MeetingAnalysisState,
)
from apps.meetings.models import Meeting
from apps.projects.models import Project
from src.llm.providers.base import CompletionResult


class _FakeProvider:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete_chat(self, **kwargs) -> CompletionResult:
        content = self._responses[self.calls]
        self.calls += 1
        return CompletionResult(content=content, model="fake", latency_sec=0.01)


def _setup_with_typo():
    project = Project.objects.create(name="Pipeline Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Pipeline Meeting",
        sample_id="pipeline_meeting",
    )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="LankGraph",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        entity=entity,
        mention_text="LankGraph",
        normalized_text="LankGraph",
        category=EntityCategory.SYSTEM,
        pipeline_version="t",
    )
    return meeting, entity


def _ok_response(entity: EntityDictionary, *, corrected: bool = True) -> str:
    name = "LangGraph" if corrected else entity.canonical_name
    return json.dumps(
        {
            "entities": [
                {
                    "id": str(entity.id),
                    "canonical_name": entity.canonical_name,
                    "category": entity.category,
                    "quote": "LankGraph",
                    "perplexity_normalize_entity": name,
                    "name_corrected": corrected,
                }
            ]
        }
    )


@pytest.mark.django_db
def test_pipeline_apply_renames_and_audits() -> None:
    meeting, entity = _setup_with_typo()
    provider = _FakeProvider([_ok_response(entity)])
    result = run_meeting_entity_normalize(meeting, apply=True, provider=provider)
    assert result.ok
    assert result.renamed == 1
    entity.refresh_from_db()
    assert entity.canonical_name == "LangGraph"
    state = MeetingAnalysisState.objects.get(meeting=meeting)
    audit = state.metadata["perplexity_normalize"]
    assert audit["status"] == "ok"
    assert audit["apply"]["renamed"] == 1
    assert audit["ui_report"]["renamed"] == 1
    assert audit["ui_report"]["items"][0]["action"] == "rename"
    assert audit["ui_report"]["items"][0]["new_name"] == "LangGraph"


@pytest.mark.django_db
def test_pipeline_chunk_failure_does_not_write_dictionary() -> None:
    meeting, entity = _setup_with_typo()
    provider = _FakeProvider(["not-json", "still-bad"])
    result = run_meeting_entity_normalize(meeting, apply=True, provider=provider)
    assert not result.ok
    entity.refresh_from_db()
    assert entity.canonical_name == "LankGraph"
    state = MeetingAnalysisState.objects.get(meeting=meeting)
    assert state.metadata["perplexity_normalize"]["status"] == "failed"


@pytest.mark.django_db
def test_pipeline_dry_run_default() -> None:
    meeting, entity = _setup_with_typo()
    provider = _FakeProvider([_ok_response(entity)])
    result = run_meeting_entity_normalize(meeting, provider=provider)
    assert result.ok
    assert result.dry_run is True
    entity.refresh_from_db()
    assert entity.canonical_name == "LankGraph"
