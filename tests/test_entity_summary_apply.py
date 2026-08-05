"""Tests for EntitySummary apply (dry-run vs write, no MeetingSummary)."""

from __future__ import annotations

import pytest

from apps.analysis.entity_summary_apply import apply_entity_summaries
from apps.analysis.entity_summary_export import export_meeting_entity_summaries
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
from src.contracts.entity_summary import EntitySummaryOutputItem

_ALL_CATEGORIES = tuple(EntityCategory.values)


def _setup(*, category: str = EntityCategory.SYSTEM):
    project = Project.objects.create(name="Apply Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Apply Meeting",
        sample_id="apply_meeting",
    )
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="Speaker_1")
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="LangGraph",
        category=category,
    )
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        source_turn_id="t1",
        start_s=0.0,
        end_s=2.0,
        text="We use LangGraph for agents",
    )
    EntityMention.objects.create(
        meeting=meeting,
        entity=entity,
        meeting_speaker=speaker,
        speaker_turn=turn,
        mention_text="LangGraph",
        normalized_text="LangGraph",
        category=category,
        pipeline_version="t",
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )
    return meeting, entity, speaker


@pytest.mark.django_db
def test_apply_dry_run_does_not_write() -> None:
    meeting, _entity, _speaker = _setup()
    export = export_meeting_entity_summaries(meeting, categories=_ALL_CATEGORIES)
    request = export.envelope.items[0]
    validated = [
        EntitySummaryOutputItem(
            group_id=request.group_id,
            entity_id=request.entity_id,
            canonical_name=request.canonical_name,
            category=request.category,
            meeting_speaker_id=request.meeting_speaker_id,
            speaker_label=request.speaker_label,
            summary_text="Спикер использует LangGraph.",
            relation_type="current_state",
            source_mention_ids=[request.mentions[0].mention_id],
        )
    ]
    result = apply_entity_summaries(
        meeting,
        validated,
        export.items_by_group_id,
        dry_run=True,
        categories=_ALL_CATEGORIES,
    )
    assert result.created == 1
    assert EntitySummary.objects.filter(meeting=meeting).count() == 0
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_apply_writes_and_skips_meeting_summary() -> None:
    meeting, _entity, _speaker = _setup()
    MeetingSummary.objects.create(
        meeting=meeting,
        summary_text="Pre-existing overview",
        model_name="deterministic-w4-mvp",
    )
    export = export_meeting_entity_summaries(meeting, categories=_ALL_CATEGORIES)
    request = export.envelope.items[0]
    validated = [
        EntitySummaryOutputItem(
            group_id=request.group_id,
            entity_id=request.entity_id,
            canonical_name=request.canonical_name,
            category=request.category,
            meeting_speaker_id=request.meeting_speaker_id,
            speaker_label=request.speaker_label,
            summary_text="Спикер использует LangGraph.",
            relation_type="current_state",
            source_mention_ids=[],
        )
    ]
    result = apply_entity_summaries(
        meeting,
        validated,
        export.items_by_group_id,
        dry_run=False,
        model_id="test-model",
        categories=_ALL_CATEGORIES,
    )
    assert result.created == 1
    rows = list(EntitySummary.objects.filter(meeting=meeting))
    assert len(rows) == 1
    assert rows[0].summary_text == "Спикер использует LangGraph."
    assert rows[0].relation_type == "current_state"
    assert rows[0].source_refs[0]["mention_id"] == str(request.mentions[0].mention_id)

    assert MeetingSummary.objects.filter(meeting=meeting).count() == 1
    assert MeetingSummary.objects.get(meeting=meeting).summary_text == "Pre-existing overview"

    state = MeetingAnalysisState.objects.get(meeting=meeting)
    assert state.metadata["analytics_status"] == "entity_summaries_generated"
    assert state.metadata["analytics_stale"] is False
    assert state.metadata["entity_summaries_count"] == 1
    assert state.metadata["entity_summary_model_id"] == "test-model"
    assert "meeting_summary_id" not in state.metadata or state.metadata.get(
        "meeting_summary_id"
    ) is None


@pytest.mark.django_db
def test_apply_scoped_replace_preserves_other_categories() -> None:
    meeting, system_entity, speaker = _setup(category=EntityCategory.SYSTEM)
    metric_entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="Latency",
        category=EntityCategory.METRIC,
    )
    EntityMention.objects.create(
        meeting=meeting,
        entity=metric_entity,
        meeting_speaker=speaker,
        mention_text="Latency",
        normalized_text="Latency",
        category=EntityCategory.METRIC,
        pipeline_version="t",
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )
    EntitySummary.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        entity=system_entity,
        summary_text="Keep system summary",
        relation_type="current_state",
    )
    EntitySummary.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        entity=metric_entity,
        summary_text="Old metric summary",
        relation_type="current_state",
    )

    export = export_meeting_entity_summaries(
        meeting,
        categories=[EntityCategory.METRIC],
    )
    request = export.envelope.items[0]
    validated = [
        EntitySummaryOutputItem(
            group_id=request.group_id,
            entity_id=request.entity_id,
            canonical_name=request.canonical_name,
            category=request.category,
            meeting_speaker_id=request.meeting_speaker_id,
            speaker_label=request.speaker_label,
            summary_text="New metric summary",
            relation_type="problem",
            source_mention_ids=[],
        )
    ]
    apply_entity_summaries(
        meeting,
        validated,
        export.items_by_group_id,
        dry_run=False,
        categories=[EntityCategory.METRIC],
    )

    rows = {
        row.entity_id: row
        for row in EntitySummary.objects.filter(meeting=meeting).select_related("entity")
    }
    assert set(rows) == {system_entity.id, metric_entity.id}
    assert rows[system_entity.id].summary_text == "Keep system summary"
    assert rows[metric_entity.id].summary_text == "New metric summary"
    state = MeetingAnalysisState.objects.get(meeting=meeting)
    assert state.metadata["entity_summaries_count"] == 2
