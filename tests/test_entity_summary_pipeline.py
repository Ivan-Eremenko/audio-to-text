"""Tests for meeting EntitySummary pipeline (mock provider, fail-closed)."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest

from apps.analysis.entity_summary_pipeline import run_meeting_entity_summaries
from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    EntitySummary,
    MeetingAnalysisState,
    MeetingSummary,
)
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project
from src.llm.providers.base import CompletionResult

_ALL_CATEGORIES = tuple(EntityCategory.values)


class _FakeProvider:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete_chat(self, **kwargs) -> CompletionResult:
        content = self._responses[self.calls]
        self.calls += 1
        return CompletionResult(content=content, model="fake", latency_sec=0.01)


def _setup():
    project = Project.objects.create(name="Summary Pipeline Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Summary Pipeline Meeting",
        sample_id="summary_pipeline_meeting",
    )
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="Speaker_1")
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="LangGraph",
        category=EntityCategory.SYSTEM,
    )
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        source_turn_id="t1",
        start_s=0.0,
        end_s=2.0,
        text="We use LangGraph",
    )
    mention = EntityMention.objects.create(
        meeting=meeting,
        entity=entity,
        meeting_speaker=speaker,
        speaker_turn=turn,
        mention_text="LangGraph",
        normalized_text="LangGraph",
        category=EntityCategory.SYSTEM,
        pipeline_version="t",
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )
    return meeting, entity, speaker, mention


def _ok_response(meeting, entity, speaker, mention) -> str:
    from apps.analysis.entity_summary_export import export_meeting_entity_summaries

    export = export_meeting_entity_summaries(meeting, categories=_ALL_CATEGORIES)
    item = export.envelope.items[0]
    return json.dumps(
        {
            "items": [
                {
                    "group_id": str(item.group_id),
                    "entity_id": str(entity.id),
                    "canonical_name": entity.canonical_name,
                    "category": entity.category,
                    "meeting_speaker_id": str(speaker.id),
                    "speaker_label": "Speaker_1",
                    "summary_text": "Спикер использует LangGraph для агентов.",
                    "relation_type": "current_state",
                    "source_mention_ids": [str(mention.id)],
                }
            ]
        }
    )


@pytest.mark.django_db
def test_pipeline_apply_writes_audit_no_meeting_summary() -> None:
    meeting, entity, speaker, mention = _setup()
    MeetingSummary.objects.create(
        meeting=meeting,
        summary_text="Keep me",
        model_name="deterministic-w4-mvp",
    )
    provider = _FakeProvider([_ok_response(meeting, entity, speaker, mention)])
    result = run_meeting_entity_summaries(
        meeting,
        apply=True,
        provider=provider,
        model="fake-model",
        categories=_ALL_CATEGORIES,
    )
    assert result.ok
    assert result.created == 1
    assert EntitySummary.objects.filter(meeting=meeting).count() == 1
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 1
    assert MeetingSummary.objects.get(meeting=meeting).summary_text == "Keep me"

    state = MeetingAnalysisState.objects.get(meeting=meeting)
    audit = state.metadata["entity_summary"]
    assert audit["status"] == "ok"
    assert audit["apply"]["created"] == 1
    assert audit["model_id"] == "fake-model"
    assert isinstance(audit.get("ui_report"), dict)
    assert audit["ui_report"]["created"] == 1
    assert result.ui_report is not None
    assert result.ui_report["kind"] == "entity_summary"
    assert state.metadata["analytics_status"] == "entity_summaries_generated"


@pytest.mark.django_db
def test_pipeline_chunk_failure_does_not_write() -> None:
    meeting, entity, speaker, mention = _setup()
    provider = _FakeProvider(["not-json", "still-bad"])
    result = run_meeting_entity_summaries(
        meeting,
        apply=True,
        provider=provider,
        model="fake-model",
        categories=_ALL_CATEGORIES,
    )
    assert not result.ok
    assert EntitySummary.objects.filter(meeting=meeting).count() == 0
    state = MeetingAnalysisState.objects.get(meeting=meeting)
    assert state.metadata["entity_summary"]["status"] == "failed"


@pytest.mark.django_db
def test_pipeline_dry_run_default() -> None:
    meeting, entity, speaker, mention = _setup()
    provider = _FakeProvider([_ok_response(meeting, entity, speaker, mention)])
    result = run_meeting_entity_summaries(
        meeting,
        provider=provider,
        model="fake",
        categories=_ALL_CATEGORIES,
    )
    assert result.ok
    assert result.dry_run is True
    assert EntitySummary.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_pipeline_validation_failure_no_write() -> None:
    meeting, entity, speaker, mention = _setup()
    item = {
        "group_id": str(mention.id),
        "entity_id": str(entity.id),
        "canonical_name": entity.canonical_name,
        "category": entity.category,
        "meeting_speaker_id": str(speaker.id),
        "speaker_label": "Speaker_1",
        "summary_text": "x",
        "relation_type": "evidence",
        "source_mention_ids": [str(mention.id)],
    }
    # Extra row → count_mismatch (fail-closed, no DB write).
    bad = json.dumps({"items": [item, {**item, "group_id": str(uuid4())}]})
    provider = _FakeProvider([bad])
    result = run_meeting_entity_summaries(
        meeting,
        apply=True,
        provider=provider,
        model="fake",
        categories=_ALL_CATEGORIES,
    )
    assert not result.ok
    assert "validation failed" in result.error
    assert EntitySummary.objects.filter(meeting=meeting).count() == 0
    state = MeetingAnalysisState.objects.get(meeting=meeting)
    assert state.metadata["entity_summary"]["status"] == "validation_failed"


@pytest.mark.django_db
def test_pipeline_empty_selected_categories_fails() -> None:
    meeting, _entity, _speaker, _mention = _setup()
    result = run_meeting_entity_summaries(
        meeting,
        apply=True,
        model="fake",
        categories=[EntityCategory.METRIC],
    )
    assert not result.ok
    assert result.error == "no triples for selected categories"
    state = MeetingAnalysisState.objects.get(meeting=meeting)
    assert state.metadata["entity_summary"]["status"] == "empty"
    assert state.metadata["entity_summary"]["categories"] == [EntityCategory.METRIC]
