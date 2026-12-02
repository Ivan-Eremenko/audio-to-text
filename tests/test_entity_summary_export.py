"""Tests for EntitySummary export from meeting mentions."""

from __future__ import annotations

from uuid import uuid4

import pytest

from apps.analysis.entity_summary_export import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_ENTITY_SUMMARY_CATEGORIES,
    ENTITY_SUMMARY_FOLLOWING_TURNS,
    ENTITY_SUMMARY_PRECEDING_TURNS,
    export_meeting_entity_summaries,
    normalize_entity_summary_categories,
    parse_entity_summary_categories_arg,
)
from apps.analysis.models import EntityCategory, EntityDictionary, EntityMention
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project
from src.contracts.entity_summary import EXCERPT_MAX_LENGTH, make_group_id
from src.llm.entity_summary import (
    ENTITY_SUMMARY_SYSTEM_PROMPT,
    build_entity_summary_user_prompt,
)


def _meeting(*, title: str = "Summary Export Meeting") -> Meeting:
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


def _speaker(meeting: Meeting, *, label: str) -> MeetingSpeaker:
    return MeetingSpeaker.objects.create(meeting=meeting, local_label=label)


def _turn(
    meeting: Meeting,
    meeting_speaker: MeetingSpeaker | None,
    *,
    text: str,
    start_s: float,
    end_s: float | None = None,
    source_turn_id: str | None = None,
) -> SpeakerTurn:
    return SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_turn_id=source_turn_id or f"turn_{uuid4().hex[:12]}",
        start_s=start_s,
        end_s=end_s if end_s is not None else start_s + 1.0,
        text=text,
    )


def _mention(
    meeting: Meeting,
    entity: EntityDictionary,
    meeting_speaker: MeetingSpeaker | None,
    *,
    mention_text: str,
    turn_text: str = "",
    turn: SpeakerTurn | None = None,
    start_s: float = 0.0,
    needs_human_review: bool = False,
    adjudication_status: str = EntityMention.AdjudicationStatus.APPROVED,
    source_turn_id: str | None = None,
) -> EntityMention:
    if turn is None and turn_text:
        turn = _turn(
            meeting,
            meeting_speaker,
            text=turn_text,
            start_s=start_s,
            source_turn_id=source_turn_id,
        )
    return EntityMention.objects.create(
        meeting=meeting,
        entity=entity,
        meeting_speaker=meeting_speaker,
        speaker_turn=turn,
        mention_text=mention_text,
        normalized_text=mention_text,
        category=entity.category,
        pipeline_version="test-v1",
        needs_human_review=needs_human_review,
        adjudication_status=adjudication_status,
        confidence=0.9,
        start_s=start_s,
    )


_ALL_CATEGORIES = tuple(EntityCategory.values)


@pytest.mark.django_db
def test_export_groups_by_entity_and_speaker() -> None:
    meeting = _meeting()
    entity = _entity(meeting, name="LangGraph")
    sp1 = _speaker(meeting, label="Speaker_1")
    sp2 = _speaker(meeting, label="Speaker_2")
    _mention(meeting, entity, sp1, mention_text="LangGraph", turn_text="We use LangGraph", start_s=0.0)
    _mention(meeting, entity, sp2, mention_text="LangGraph", turn_text="LangGraph is slow", start_s=1.0)
    _mention(meeting, entity, sp1, mention_text="граф", turn_text="граф состояний", start_s=2.0)

    result = export_meeting_entity_summaries(meeting, categories=_ALL_CATEGORIES)

    assert result.triple_count == 2
    assert result.envelope is not None
    assert len(result.chunks) == 2
    assert all(len(chunk) == 1 for chunk in result.chunks)
    groups = {(item.entity_id, item.meeting_speaker_id) for item in result.envelope.items}
    assert groups == {(entity.id, sp1.id), (entity.id, sp2.id)}

    sp1_item = next(i for i in result.envelope.items if i.meeting_speaker_id == sp1.id)
    assert sp1_item.group_id == make_group_id(meeting.id, entity.id, sp1.id)
    assert sp1_item.speaker_label == "Speaker_1"
    assert len(sp1_item.mentions) == 2
    assert sp1_item.mentions[0].turn_excerpt == "We use LangGraph"


@pytest.mark.django_db
def test_export_neighbor_window_middle_and_edges() -> None:
    meeting = _meeting(title="Neighbor Window")
    sp_a = _speaker(meeting, label="A")
    sp_b = _speaker(meeting, label="B")
    turns = [
        _turn(meeting, sp_a, text=f"turn-{i}", start_s=float(i))
        for i in range(7)
    ]
    # Mix speakers across the chain (neighbors are speaker-agnostic).
    for i, turn in enumerate(turns):
        if i % 2 == 1:
            turn.meeting_speaker = sp_b
            turn.save(update_fields=["meeting_speaker"])

    entity = _entity(meeting, name="Orchestration", category=EntityCategory.BUSINESS_PROCESS)

    mid = _mention(
        meeting,
        entity,
        sp_a,
        mention_text="orchestration",
        turn=turns[3],
        start_s=3.0,
    )
    first = _mention(
        meeting,
        entity,
        sp_a,
        mention_text="orch-first",
        turn=turns[0],
        start_s=0.0,
    )
    near_end = _mention(
        meeting,
        entity,
        sp_b,
        mention_text="orch-near-end",
        turn=turns[5],
        start_s=5.0,
    )

    result = export_meeting_entity_summaries(
        meeting,
        categories=[EntityCategory.BUSINESS_PROCESS],
    )
    assert result.triple_count == 2
    by_mention = {
        m.mention_id: m
        for item in result.envelope.items
        for m in item.mentions
    }

    mid_ref = by_mention[mid.id]
    assert [t.text for t in mid_ref.preceding_turns] == ["turn-1", "turn-2"]
    assert [t.text for t in mid_ref.following_turns] == ["turn-4", "turn-5", "turn-6"]
    assert mid_ref.turn_excerpt == "turn-3"
    assert all(t.turn_id != turns[3].id for t in mid_ref.preceding_turns + mid_ref.following_turns)
    assert mid_ref.preceding_turns[0].speaker_label == "B"
    assert mid_ref.preceding_turns[1].speaker_label == "A"

    first_ref = by_mention[first.id]
    assert first_ref.preceding_turns == []
    assert [t.text for t in first_ref.following_turns] == ["turn-1", "turn-2", "turn-3"]

    near_end_ref = by_mention[near_end.id]
    assert [t.text for t in near_end_ref.preceding_turns] == ["turn-3", "turn-4"]
    assert [t.text for t in near_end_ref.following_turns] == ["turn-6"]

    assert ENTITY_SUMMARY_PRECEDING_TURNS == 2
    assert ENTITY_SUMMARY_FOLLOWING_TURNS == 3


@pytest.mark.django_db
def test_export_neighbor_window_without_speaker_turn() -> None:
    meeting = _meeting(title="No Turn Window")
    entity = _entity(meeting, name="MetricX", category=EntityCategory.METRIC)
    sp = _speaker(meeting, label="S1")
    _turn(meeting, sp, text="noise", start_s=0.0)
    _mention(meeting, entity, sp, mention_text="MetricX")  # no speaker_turn

    item = export_meeting_entity_summaries(
        meeting,
        categories=[EntityCategory.METRIC],
    ).envelope.items[0]
    assert item.mentions[0].preceding_turns == []
    assert item.mentions[0].following_turns == []
    assert item.mentions[0].turn_id is None


@pytest.mark.django_db
def test_export_neighbor_texts_truncated() -> None:
    meeting = _meeting(title="Neighbor Trunc")
    sp = _speaker(meeting, label="S1")
    long_text = "y" * (EXCERPT_MAX_LENGTH + 80)
    t0 = _turn(meeting, sp, text=long_text, start_s=0.0)
    t1 = _turn(meeting, sp, text="anchor with entity", start_s=1.0)
    t2 = _turn(meeting, sp, text=long_text, start_s=2.0)
    entity = _entity(meeting, name="Sys", category=EntityCategory.SYSTEM)
    _mention(meeting, entity, sp, mention_text="Sys", turn=t1, start_s=1.0)

    ref = export_meeting_entity_summaries(
        meeting,
        categories=_ALL_CATEGORIES,
    ).envelope.items[0].mentions[0]
    assert len(ref.preceding_turns[0].text) == EXCERPT_MAX_LENGTH
    assert len(ref.following_turns[0].text) == EXCERPT_MAX_LENGTH
    assert ref.preceding_turns[0].turn_id == t0.id
    assert ref.following_turns[0].turn_id == t2.id


def test_entity_summary_prompt_requires_conversation_window() -> None:
    assert "preceding_turns" in ENTITY_SUMMARY_SYSTEM_PROMPT
    assert "following_turns" in ENTITY_SUMMARY_SYSTEM_PROMPT
    assert "conversational window" in ENTITY_SUMMARY_SYSTEM_PROMPT.lower()
    prompt = build_entity_summary_user_prompt([])
    assert "PREV" in prompt
    assert "ANCHOR" in prompt
    assert "NEXT" in prompt


@pytest.mark.django_db
def test_export_excludes_rejected_and_unreviewed_by_default() -> None:
    meeting = _meeting(title="Scope Filters")
    entity = _entity(meeting, name="Bitrix")
    sp = _speaker(meeting, label="S1")
    _mention(meeting, entity, sp, mention_text="ok", turn_text="ok text", start_s=0.0)
    _mention(
        meeting,
        entity,
        sp,
        mention_text="draft",
        turn_text="draft text",
        start_s=1.0,
        needs_human_review=True,
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )
    other = _entity(meeting, name="RejectedOnly")
    _mention(
        meeting,
        other,
        sp,
        mention_text="gone",
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )

    default = export_meeting_entity_summaries(meeting, categories=_ALL_CATEGORIES)
    assert default.triple_count == 1
    assert default.envelope.items[0].entity_id == entity.id
    assert len(default.envelope.items[0].mentions) == 1

    with_drafts = export_meeting_entity_summaries(
        meeting,
        include_unreviewed=True,
        categories=_ALL_CATEGORIES,
    )
    assert with_drafts.triple_count == 1
    assert len(with_drafts.envelope.items[0].mentions) == 2


@pytest.mark.django_db
def test_export_chunking() -> None:
    meeting = _meeting(title="Chunking")
    sp = _speaker(meeting, label="S1")
    for index in range(5):
        entity = _entity(meeting, name=f"E{index}")
        _mention(
            meeting,
            entity,
            sp,
            mention_text=f"e{index}",
            turn_text=f"text {index}",
            start_s=float(index),
        )

    result = export_meeting_entity_summaries(
        meeting,
        chunk_size=2,
        categories=_ALL_CATEGORIES,
    )
    assert result.triple_count == 5
    assert len(result.chunks) == 3
    assert [len(c) for c in result.chunks] == [2, 2, 1]

    default_result = export_meeting_entity_summaries(
        meeting,
        categories=_ALL_CATEGORIES,
    )
    assert DEFAULT_CHUNK_SIZE == 1
    assert [len(c) for c in default_result.chunks] == [1, 1, 1, 1, 1]


@pytest.mark.django_db
def test_export_truncates_excerpt() -> None:
    meeting = _meeting(title="Excerpt Trunc")
    entity = _entity(meeting, name="Sys")
    sp = _speaker(meeting, label="S1")
    long_text = "x" * (EXCERPT_MAX_LENGTH + 50)
    _mention(meeting, entity, sp, mention_text="Sys", turn_text=long_text)

    item = export_meeting_entity_summaries(
        meeting,
        categories=_ALL_CATEGORIES,
    ).envelope.items[0]
    assert len(item.mentions[0].turn_excerpt) == EXCERPT_MAX_LENGTH


@pytest.mark.django_db
def test_export_filters_by_categories() -> None:
    meeting = _meeting(title="Category Filter")
    sp = _speaker(meeting, label="S1")
    metric = _entity(meeting, name="Latency", category=EntityCategory.METRIC)
    system = _entity(meeting, name="LangGraph", category=EntityCategory.SYSTEM)
    document = _entity(meeting, name="Spec", category=EntityCategory.DOCUMENT)
    _mention(meeting, metric, sp, mention_text="Latency", turn_text="latency is high", start_s=0.0)
    _mention(meeting, system, sp, mention_text="LangGraph", turn_text="use LangGraph", start_s=1.0)
    _mention(meeting, document, sp, mention_text="Spec", turn_text="see Spec", start_s=2.0)

    filtered = export_meeting_entity_summaries(
        meeting,
        categories=[EntityCategory.METRIC, EntityCategory.CONSTRAINT],
    )
    assert filtered.triple_count == 1
    assert filtered.envelope.items[0].entity_id == metric.id
    assert filtered.envelope.items[0].category == EntityCategory.METRIC

    defaulted = export_meeting_entity_summaries(meeting)
    assert defaulted.triple_count == 1
    assert defaulted.envelope.items[0].entity_id == metric.id

    docs_only = export_meeting_entity_summaries(
        meeting,
        categories=[EntityCategory.DOCUMENT],
    )
    assert docs_only.triple_count == 1
    assert docs_only.envelope.items[0].entity_id == document.id

    none_matching = export_meeting_entity_summaries(
        meeting,
        categories=[EntityCategory.ROLE],
    )
    assert none_matching.triple_count == 0


def test_normalize_and_parse_categories() -> None:
    assert normalize_entity_summary_categories(None) == DEFAULT_ENTITY_SUMMARY_CATEGORIES
    assert normalize_entity_summary_categories([]) == ()
    assert normalize_entity_summary_categories(
        ["metric", "bogus", "metric", "constraint"]
    ) == (EntityCategory.METRIC, EntityCategory.CONSTRAINT)
    assert parse_entity_summary_categories_arg("all") == tuple(EntityCategory.values)
    assert parse_entity_summary_categories_arg("") == DEFAULT_ENTITY_SUMMARY_CATEGORIES
    assert parse_entity_summary_categories_arg("business_process,metric") == (
        EntityCategory.BUSINESS_PROCESS,
        EntityCategory.METRIC,
    )
