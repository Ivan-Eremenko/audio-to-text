"""Export Meeting–Speaker–Entity triples for EntitySummary LLM generation."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from uuid import UUID

from django.utils.translation import gettext as _

from apps.analysis.models import EntityCategory, EntityMention
from apps.analysis.services import exclude_rejected_mentions
from apps.diarization.models import SpeakerTurn
from src.contracts.entity_summary import (
    EXCERPT_MAX_LENGTH,
    EntitySummaryContextTurn,
    EntitySummaryEnvelope,
    EntitySummaryInputItem,
    EntitySummaryMentionRef,
    make_group_id,
)

DEFAULT_CHUNK_SIZE = 1

ENTITY_SUMMARY_PRECEDING_TURNS = 2
ENTITY_SUMMARY_FOLLOWING_TURNS = 3

DEFAULT_ENTITY_SUMMARY_CATEGORIES: tuple[str, ...] = (
    EntityCategory.BUSINESS_PROCESS,
    EntityCategory.CONSTRAINT,
    EntityCategory.METRIC,
)

_ALLOWED_CATEGORIES = frozenset(EntityCategory.values)


def normalize_entity_summary_categories(
    categories: Collection[str] | None,
) -> tuple[str, ...]:
    """
    Resolve the category filter for EntitySummary export/apply.

    ``None`` → product defaults (business_process, constraint, metric).
    Otherwise keep only valid ``EntityCategory`` values (order-preserving, deduped).
    """
    if categories is None:
        return DEFAULT_ENTITY_SUMMARY_CATEGORIES
    seen: set[str] = set()
    out: list[str] = []
    for raw in categories:
        value = str(raw).strip()
        if value not in _ALLOWED_CATEGORIES or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return tuple(out)


def parse_entity_summary_categories_arg(raw: str) -> tuple[str, ...]:
    """Parse CLI ``--categories`` (comma-separated values or ``all``)."""
    text = (raw or "").strip()
    if not text:
        return DEFAULT_ENTITY_SUMMARY_CATEGORIES
    if text.casefold() == "all":
        return tuple(EntityCategory.values)
    parts = [part.strip() for part in text.split(",") if part.strip()]
    resolved = normalize_entity_summary_categories(parts)
    if not resolved:
        allowed = ", ".join(EntityCategory.values)
        raise ValueError(
            f"No valid categories in {raw!r}. Use comma-separated values or 'all'. "
            f"Allowed: {allowed}"
        )
    return resolved


@dataclass(frozen=True)
class MeetingEntitySummaryExport:
    """Result of exporting one meeting for entity-summary generation."""

    envelope: EntitySummaryEnvelope | None
    chunks: list[list[EntitySummaryInputItem]]
    triple_count: int
    items_by_group_id: dict[UUID, EntitySummaryInputItem]


def _speaker_label(meeting_speaker) -> str:
    if meeting_speaker is None:
        return _("Unknown speaker")
    if meeting_speaker.speaker_id and meeting_speaker.speaker:
        label = meeting_speaker.speaker.display_name
    else:
        label = meeting_speaker.local_label
    return (label or "").strip() or _("Unknown speaker")


def _turn_excerpt(mention: EntityMention) -> str:
    turn = mention.speaker_turn
    if turn is not None and (turn.text or "").strip():
        return turn.text.strip()[:EXCERPT_MAX_LENGTH]
    evidence = (mention.context_evidence or "").strip()
    if evidence:
        return evidence[:EXCERPT_MAX_LENGTH]
    return (mention.mention_text or "").strip()[:EXCERPT_MAX_LENGTH]


def _load_meeting_turns(meeting) -> list[SpeakerTurn]:
    """Chronological SpeakerTurns for a meeting (any speaker)."""
    return list(
        SpeakerTurn.objects.filter(meeting=meeting)
        .select_related("meeting_speaker", "meeting_speaker__speaker")
        .order_by("start_s", "id")
    )


def _context_turn(turn: SpeakerTurn) -> EntitySummaryContextTurn:
    return EntitySummaryContextTurn(
        turn_id=turn.id,
        source_turn_id=(turn.source_turn_id or "").strip(),
        speaker_label=_speaker_label(turn.meeting_speaker),
        text=(turn.text or "").strip()[:EXCERPT_MAX_LENGTH],
        start_s=turn.start_s,
    )


def _neighbor_turns(
    turns: Sequence[SpeakerTurn],
    index_by_id: dict[UUID, int],
    turn_id: UUID | None,
    *,
    preceding: int = ENTITY_SUMMARY_PRECEDING_TURNS,
    following: int = ENTITY_SUMMARY_FOLLOWING_TURNS,
) -> tuple[list[EntitySummaryContextTurn], list[EntitySummaryContextTurn]]:
    """
    Slice −preceding / +following neighbors around ``turn_id``.

    The anchor turn itself is excluded. At meeting edges, return whatever exists.
    """
    if turn_id is None:
        return [], []
    index = index_by_id.get(turn_id)
    if index is None:
        return [], []
    prev_slice = turns[max(0, index - preceding) : index]
    next_slice = turns[index + 1 : index + 1 + following]
    return (
        [_context_turn(t) for t in prev_slice],
        [_context_turn(t) for t in next_slice],
    )


def _mention_ref(
    mention: EntityMention,
    *,
    preceding_turns: list[EntitySummaryContextTurn] | None = None,
    following_turns: list[EntitySummaryContextTurn] | None = None,
) -> EntitySummaryMentionRef:
    turn = mention.speaker_turn
    return EntitySummaryMentionRef(
        mention_id=mention.id,
        mention_text=(mention.mention_text or "").strip(),
        turn_excerpt=_turn_excerpt(mention),
        turn_id=mention.speaker_turn_id,
        source_turn_id=(turn.source_turn_id if turn is not None else "") or "",
        start_s=mention.start_s,
        preceding_turns=list(preceding_turns or []),
        following_turns=list(following_turns or []),
    )


def _chunk_items(
    items: list[EntitySummaryInputItem],
    chunk_size: int,
) -> list[list[EntitySummaryInputItem]]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not items:
        return []
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _mentions_queryset(
    meeting,
    *,
    include_unreviewed: bool,
    categories: Collection[str],
):
    query = (
        EntityMention.objects.filter(
            meeting=meeting,
            entity_id__isnull=False,
            entity__category__in=list(categories),
        )
        .select_related(
            "entity",
            "meeting_speaker",
            "meeting_speaker__speaker",
            "speaker_turn",
        )
        .order_by(
            "entity_id",
            "meeting_speaker_id",
            "speaker_turn__start_s",
            "start_s",
            "created_at",
            "id",
        )
    )
    query = exclude_rejected_mentions(query)
    if not include_unreviewed:
        query = query.filter(needs_human_review=False)
    return query


def export_meeting_entity_summaries(
    meeting,
    *,
    include_unreviewed: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    categories: Collection[str] | None = None,
) -> MeetingEntitySummaryExport:
    """
    Group non-rejected mentions into (entity, meeting_speaker) triples.

    Default scope matches the deterministic stub: reviewed only
    (``needs_human_review=False``). Pass ``include_unreviewed=True`` to include
    draft mentions still awaiting review.

    ``categories=None`` uses ``DEFAULT_ENTITY_SUMMARY_CATEGORIES`` (not all).
    An empty resolved list yields zero triples.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    resolved = normalize_entity_summary_categories(categories)
    if not resolved:
        return MeetingEntitySummaryExport(
            envelope=None,
            chunks=[],
            triple_count=0,
            items_by_group_id={},
        )

    mentions = list(
        _mentions_queryset(
            meeting,
            include_unreviewed=include_unreviewed,
            categories=resolved,
        )
    )
    meeting_turns = _load_meeting_turns(meeting)
    turn_index = {turn.id: i for i, turn in enumerate(meeting_turns)}

    grouped: dict[tuple, list[EntityMention]] = defaultdict(list)
    for mention in mentions:
        key = (mention.entity_id, mention.meeting_speaker_id)
        grouped[key].append(mention)

    items: list[EntitySummaryInputItem] = []
    sorted_groups = sorted(
        grouped.items(),
        key=lambda pair: (
            pair[1][0].entity.canonical_name,
            pair[1][0].entity.category,
            _speaker_label(pair[1][0].meeting_speaker),
            pair[0][0],
            str(pair[0][1] or ""),
        ),
    )
    for (entity_id, meeting_speaker_id), group in sorted_groups:
        entity = group[0].entity
        meeting_speaker = group[0].meeting_speaker
        mention_refs: list[EntitySummaryMentionRef] = []
        for m in group:
            preceding, following = _neighbor_turns(
                meeting_turns,
                turn_index,
                m.speaker_turn_id,
            )
            mention_refs.append(
                _mention_ref(
                    m,
                    preceding_turns=preceding,
                    following_turns=following,
                )
            )
        items.append(
            EntitySummaryInputItem(
                group_id=make_group_id(meeting.id, entity_id, meeting_speaker_id),
                entity_id=entity_id,
                canonical_name=entity.canonical_name,
                category=entity.category,
                meeting_speaker_id=meeting_speaker_id,
                speaker_label=_speaker_label(meeting_speaker),
                mentions=mention_refs,
            )
        )

    if not items:
        return MeetingEntitySummaryExport(
            envelope=None,
            chunks=[],
            triple_count=0,
            items_by_group_id={},
        )

    envelope = EntitySummaryEnvelope(
        meeting_id=meeting.id,
        project_id=meeting.project_id,
        items=items,
    )
    return MeetingEntitySummaryExport(
        envelope=envelope,
        chunks=_chunk_items(items, chunk_size),
        triple_count=len(items),
        items_by_group_id={item.group_id: item for item in items},
    )
