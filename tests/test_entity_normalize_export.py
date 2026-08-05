"""Tests for Perplexity normalize entity export from meeting mentions."""

from __future__ import annotations

import pytest

from apps.analysis.entity_normalize_export import (
    DEFAULT_CHUNK_SIZE,
    export_meeting_entities_for_normalize,
)
from apps.analysis.models import EntityCategory, EntityDictionary, EntityMention
from apps.meetings.models import Meeting
from apps.projects.models import Project
from src.contracts.perplexity_normalize import QUOTE_MAX_LENGTH


def _project_meeting(*, title: str = "Normalize Export Meeting") -> Meeting:
    project = Project.objects.create(name=f"Project for {title}")
    return Meeting.objects.create(
        project=project,
        title=title,
        sample_id=title.lower().replace(" ", "_")[:64],
    )


def _entity(meeting: Meeting, *, name: str, category: str = EntityCategory.SYSTEM) -> EntityDictionary:
    return EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name=name,
        category=category,
    )


def _mention(
    meeting: Meeting,
    entity: EntityDictionary | None,
    *,
    mention_text: str = "",
    context_evidence: str = "",
    confidence: float | None = 0.5,
    start_s: float | None = 0.0,
    adjudication_status: str = EntityMention.AdjudicationStatus.DRAFT,
    category: str | None = None,
) -> EntityMention:
    return EntityMention.objects.create(
        meeting=meeting,
        entity=entity,
        mention_text=mention_text,
        normalized_text=mention_text or (entity.canonical_name if entity else ""),
        category=category or (entity.category if entity else EntityCategory.SYSTEM),
        confidence=confidence,
        start_s=start_s,
        context_evidence=context_evidence,
        adjudication_status=adjudication_status,
        pipeline_version="test-v1",
    )


@pytest.mark.django_db
def test_happy_path_two_entities_neutral() -> None:
    meeting = _project_meeting()
    e1 = _entity(meeting, name="Bitrix24")
    e2 = _entity(meeting, name="LangGraph")
    _mention(meeting, e1, mention_text="наш CRM Bitrix24", confidence=0.9)
    _mention(meeting, e2, mention_text="используем LankGraph", confidence=0.8)

    result = export_meeting_entities_for_normalize(meeting)

    assert result.entity_count == 2
    assert result.envelope is not None
    assert result.envelope.meeting_id == meeting.id
    assert result.envelope.project_id == meeting.project_id
    assert len(result.chunks) == 1
    assert result.chunks[0] == result.envelope.batch

    ids = {item.id for item in result.envelope.batch.entities}
    assert ids == {e1.id, e2.id}
    for item in result.envelope.batch.entities:
        assert item.perplexity_normalize_entity == item.canonical_name
        assert item.name_corrected is False
        assert item.flag_matches_names() is True


@pytest.mark.django_db
def test_rejected_excluded() -> None:
    meeting = _project_meeting(title="Rejected Scope")
    keep = _entity(meeting, name="KeepMe")
    only_rejected = _entity(meeting, name="Gone")
    _mention(meeting, keep, mention_text="keep", confidence=0.9)
    _mention(
        meeting,
        only_rejected,
        mention_text="gone",
        confidence=0.99,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )
    _mention(
        meeting,
        keep,
        mention_text="also rejected keep mention",
        confidence=0.99,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )

    result = export_meeting_entities_for_normalize(meeting)
    assert result.entity_count == 1
    assert result.envelope is not None
    assert result.envelope.batch.entities[0].id == keep.id


@pytest.mark.django_db
def test_distinct_picks_highest_confidence_quote() -> None:
    meeting = _project_meeting(title="Distinct Quote")
    entity = _entity(meeting, name="CRM")
    _mention(meeting, entity, mention_text="low conf", confidence=0.2, start_s=1.0)
    _mention(meeting, entity, mention_text="best quote", confidence=0.95, start_s=5.0)
    _mention(meeting, entity, mention_text="mid", confidence=0.5, start_s=2.0)

    result = export_meeting_entities_for_normalize(meeting)
    assert result.entity_count == 1
    assert result.envelope is not None
    assert result.envelope.batch.entities[0].quote == "best quote"


@pytest.mark.django_db
def test_quote_fallback_and_empty() -> None:
    meeting = _project_meeting(title="Quote Fallback")
    with_evidence = _entity(meeting, name="Alpha")
    empty = _entity(meeting, name="Beta")
    _mention(
        meeting,
        with_evidence,
        mention_text="   ",
        context_evidence="  evidence text  ",
        confidence=0.7,
    )
    _mention(
        meeting,
        empty,
        mention_text="",
        context_evidence="",
        confidence=0.7,
    )

    result = export_meeting_entities_for_normalize(meeting)
    assert result.entity_count == 2
    assert result.envelope is not None
    by_name = {item.canonical_name: item for item in result.envelope.batch.entities}
    assert by_name["Alpha"].quote == "evidence text"
    assert by_name["Beta"].quote == ""


@pytest.mark.django_db
def test_quote_truncate() -> None:
    meeting = _project_meeting(title="Quote Truncate")
    entity = _entity(meeting, name="Doc")
    long_text = "x" * (QUOTE_MAX_LENGTH + 50)
    _mention(meeting, entity, mention_text=long_text, confidence=0.9)

    result = export_meeting_entities_for_normalize(meeting)
    assert result.envelope is not None
    quote = result.envelope.batch.entities[0].quote
    assert len(quote) == QUOTE_MAX_LENGTH
    assert quote == "x" * QUOTE_MAX_LENGTH


@pytest.mark.django_db
def test_unlinked_mentions_skipped() -> None:
    meeting = _project_meeting(title="Unlinked")
    linked = _entity(meeting, name="Linked")
    _mention(meeting, linked, mention_text="linked", confidence=0.8)
    _mention(meeting, None, mention_text="orphan", confidence=0.99)

    result = export_meeting_entities_for_normalize(meeting)
    assert result.entity_count == 1
    assert result.envelope is not None
    assert result.envelope.batch.entities[0].id == linked.id


@pytest.mark.django_db
def test_scope_approved_or_changed() -> None:
    meeting = _project_meeting(title="Approved Scope")
    draft_e = _entity(meeting, name="DraftOnly")
    approved_e = _entity(meeting, name="ApprovedOne")
    changed_e = _entity(meeting, name="ChangedOne")
    _mention(
        meeting,
        draft_e,
        mention_text="draft",
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )
    _mention(
        meeting,
        approved_e,
        mention_text="approved",
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )
    _mention(
        meeting,
        changed_e,
        mention_text="changed",
        adjudication_status=EntityMention.AdjudicationStatus.CHANGED,
    )

    result = export_meeting_entities_for_normalize(
        meeting, scope="approved_or_changed"
    )
    assert result.entity_count == 2
    assert result.envelope is not None
    ids = {item.id for item in result.envelope.batch.entities}
    assert ids == {approved_e.id, changed_e.id}


@pytest.mark.django_db
def test_empty_meeting() -> None:
    meeting = _project_meeting(title="Empty Meeting")
    result = export_meeting_entities_for_normalize(meeting)
    assert result.entity_count == 0
    assert result.envelope is None
    assert result.chunks == []


@pytest.mark.django_db
def test_chunking_five_entities_size_two() -> None:
    meeting = _project_meeting(title="Chunk Meeting")
    entities = [
        _entity(meeting, name=f"Entity{i:02d}")
        for i in range(5)
    ]
    for entity in entities:
        _mention(meeting, entity, mention_text=entity.canonical_name, confidence=0.8)

    result = export_meeting_entities_for_normalize(meeting, chunk_size=2)
    assert result.entity_count == 5
    assert result.envelope is not None
    assert len(result.chunks) == 3
    assert [len(c.entities) for c in result.chunks] == [2, 2, 1]

    chunk_ids = [item.id for chunk in result.chunks for item in chunk.entities]
    full_ids = [item.id for item in result.envelope.batch.entities]
    assert chunk_ids == full_ids
    assert set(chunk_ids) == {e.id for e in entities}

    # Stable alphabetical order by canonical_name.
    names = [item.canonical_name for item in result.envelope.batch.entities]
    assert names == sorted(names)


@pytest.mark.django_db
def test_envelope_meta_and_default_chunk_size() -> None:
    meeting = _project_meeting(title="Meta Meeting")
    entity = _entity(meeting, name="Solo")
    _mention(meeting, entity, mention_text="solo", confidence=0.6)

    result = export_meeting_entities_for_normalize(meeting)
    assert result.envelope is not None
    assert result.envelope.meeting_id == meeting.id
    assert result.envelope.project_id == meeting.project_id
    assert DEFAULT_CHUNK_SIZE == 30
    assert len(result.chunks) == 1


@pytest.mark.django_db
def test_invalid_scope_and_chunk_size() -> None:
    meeting = _project_meeting(title="Invalid Args")
    with pytest.raises(ValueError, match="scope"):
        export_meeting_entities_for_normalize(meeting, scope="all")
    with pytest.raises(ValueError, match="chunk_size"):
        export_meeting_entities_for_normalize(meeting, chunk_size=0)
