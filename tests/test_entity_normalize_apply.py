"""Tests for apply_entity_normalizations (rename/merge/dry-run)."""

from __future__ import annotations

import pytest

from apps.analysis.entity_normalize_apply import apply_entity_normalizations
from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    EntitySummary,
    MeetingAnalysisState,
)
from apps.analysis.services import get_or_create_analysis_state
from apps.meetings.models import Meeting
from apps.projects.models import Project
from src.contracts.perplexity_normalize import seed_normalize_item


def _setup():
    project = Project.objects.create(name="Normalize Apply")
    meeting = Meeting.objects.create(
        project=project,
        title="Apply Meeting",
        sample_id="apply_meeting",
    )
    return project, meeting


@pytest.mark.django_db
def test_rename_adds_alias_and_updates_name() -> None:
    _project, meeting = _setup()
    entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="LankGraph",
        category=EntityCategory.SYSTEM,
        aliases=["lg"],
    )
    EntityMention.objects.create(
        meeting=meeting,
        entity=entity,
        mention_text="LankGraph",
        normalized_text="LankGraph",
        category=EntityCategory.SYSTEM,
        pipeline_version="t",
    )
    item = seed_normalize_item(
        id=entity.id,
        canonical_name="LankGraph",
        category="system",
    ).model_copy(
        update={"perplexity_normalize_entity": "LangGraph", "name_corrected": True}
    )

    result = apply_entity_normalizations([item], meeting=meeting, dry_run=False)
    entity.refresh_from_db()
    assert result.renamed == 1
    assert entity.canonical_name == "LangGraph"
    assert "LankGraph" in entity.aliases
    assert entity.canonicalization_method == "perplexity_normalized"


@pytest.mark.django_db
def test_dry_run_does_not_write() -> None:
    _project, meeting = _setup()
    entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="LankGraph",
        category=EntityCategory.SYSTEM,
    )
    item = seed_normalize_item(
        id=entity.id,
        canonical_name="LankGraph",
        category="system",
    ).model_copy(
        update={"perplexity_normalize_entity": "LangGraph", "name_corrected": True}
    )
    result = apply_entity_normalizations([item], meeting=meeting, dry_run=True)
    entity.refresh_from_db()
    assert result.renamed == 1
    assert result.dry_run is True
    assert entity.canonical_name == "LankGraph"


@pytest.mark.django_db
def test_merge_on_collision_and_stale_analytics() -> None:
    _project, meeting = _setup()
    survivor = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="LangGraph",
        category=EntityCategory.SYSTEM,
        confidence=0.5,
        description="survivor desc",
        source="gold",
    )
    loser = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="LankGraph",
        category=EntityCategory.SYSTEM,
        confidence=0.9,
        description="loser desc",
        source="llm",
        aliases=["typo"],
    )
    mention = EntityMention.objects.create(
        meeting=meeting,
        entity=loser,
        mention_text="LankGraph",
        normalized_text="LankGraph",
        category=EntityCategory.SYSTEM,
        pipeline_version="t",
    )
    EntitySummary.objects.create(
        meeting=meeting,
        entity=survivor,
        summary_text="about langgraph",
    )
    get_or_create_analysis_state(meeting)

    item = seed_normalize_item(
        id=loser.id,
        canonical_name="LankGraph",
        category="system",
    ).model_copy(
        update={"perplexity_normalize_entity": "LangGraph", "name_corrected": True}
    )
    result = apply_entity_normalizations([item], meeting=meeting, dry_run=False)

    assert result.merged == 1
    mention.refresh_from_db()
    assert mention.entity_id == survivor.id
    assert not EntityDictionary.objects.filter(id=loser.id).exists()
    survivor.refresh_from_db()
    assert "LankGraph" in survivor.aliases
    assert "typo" in survivor.aliases
    # higher confidence from loser wins description/source/confidence
    assert survivor.confidence == 0.9
    assert survivor.description == "loser desc"
    assert survivor.source == "llm"
    state = MeetingAnalysisState.objects.get(meeting=meeting)
    assert state.metadata.get("analytics_stale") is True
    # EntitySummary still points at survivor (no transfer of loser summaries in v1)
    assert EntitySummary.objects.filter(meeting=meeting, entity=survivor).exists()


@pytest.mark.django_db
def test_name_corrected_false_is_noop() -> None:
    _project, meeting = _setup()
    entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="Bitrix24",
        category=EntityCategory.SYSTEM,
    )
    item = seed_normalize_item(
        id=entity.id,
        canonical_name="Bitrix24",
        category="system",
    )
    result = apply_entity_normalizations([item], meeting=meeting, dry_run=False)
    assert result.renamed == 0
    assert result.merged == 0
    entity.refresh_from_db()
    assert entity.canonical_name == "Bitrix24"
