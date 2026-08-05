"""Export EntityDictionary rows for Perplexity name-normalization."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from apps.analysis.models import EntityMention
from apps.analysis.services import exclude_rejected_mentions
from src.contracts.perplexity_normalize import (
    QUOTE_MAX_LENGTH,
    EntityNormalizeBatch,
    EntityNormalizeEnvelope,
    EntityNormalizeItem,
    seed_normalize_item,
)

DEFAULT_CHUNK_SIZE = 30
NORMALIZE_EXPORT_SCOPES = frozenset({"non_rejected", "approved_or_changed"})


@dataclass(frozen=True)
class MeetingNormalizeExport:
    """Result of exporting one meeting for normalize (API / CLI ready)."""

    envelope: EntityNormalizeEnvelope | None
    chunks: list[EntityNormalizeBatch]
    entity_count: int


def _pick_quote_mention(mentions: Iterable[EntityMention]) -> EntityMention:
    """Pick the best mention for a quote: confidence DESC, then start_s ASC."""
    mentions_list = list(mentions)
    if not mentions_list:
        raise ValueError("mentions must be non-empty")

    def rank_key(mention: EntityMention) -> tuple:
        return (
            0 if mention.confidence is not None else 1,
            -(mention.confidence if mention.confidence is not None else 0.0),
            0 if mention.start_s is not None else 1,
            mention.start_s if mention.start_s is not None else 0.0,
            mention.created_at,
            mention.id,
        )

    return min(mentions_list, key=rank_key)


def _quote_from_mention(mention: EntityMention) -> str:
    """Build quote text: mention_text, else context_evidence; trim to contract max."""
    raw = (mention.mention_text or "").strip() or (mention.context_evidence or "").strip()
    return raw[:QUOTE_MAX_LENGTH]


def _chunk_items(
    items: list[EntityNormalizeItem],
    chunk_size: int,
) -> list[EntityNormalizeBatch]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if not items:
        return []
    return [
        EntityNormalizeBatch(entities=items[i : i + chunk_size])
        for i in range(0, len(items), chunk_size)
    ]


def _mentions_queryset(meeting, *, scope: str):
    query = EntityMention.objects.filter(
        meeting=meeting,
        entity_id__isnull=False,
    ).select_related("entity")

    if scope == "non_rejected":
        return exclude_rejected_mentions(query)
    if scope == "approved_or_changed":
        return query.filter(
            adjudication_status__in=[
                EntityMention.AdjudicationStatus.APPROVED,
                EntityMention.AdjudicationStatus.CHANGED,
            ]
        )
    raise ValueError(f"Unsupported normalize export scope: {scope}")


def export_meeting_entities_for_normalize(
    meeting,
    *,
    scope: str = "non_rejected",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> MeetingNormalizeExport:
    """Build neutral EntityNormalize payload(s) for a meeting's dictionary entities."""
    if scope not in NORMALIZE_EXPORT_SCOPES:
        raise ValueError(f"Unsupported normalize export scope: {scope}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")

    mentions = list(_mentions_queryset(meeting, scope=scope))
    by_entity: dict = defaultdict(list)
    for mention in mentions:
        by_entity[mention.entity_id].append(mention)

    items: list[EntityNormalizeItem] = []
    # Sort by dictionary fields for stable output.
    entity_groups = sorted(
        by_entity.items(),
        key=lambda pair: (
            pair[1][0].entity.canonical_name,
            pair[1][0].entity.category,
            pair[0],
        ),
    )
    for _entity_id, group in entity_groups:
        entity = group[0].entity
        quote_mention = _pick_quote_mention(group)
        items.append(
            seed_normalize_item(
                id=entity.id,
                canonical_name=entity.canonical_name,
                category=entity.category,
                quote=_quote_from_mention(quote_mention),
            )
        )

    if not items:
        return MeetingNormalizeExport(envelope=None, chunks=[], entity_count=0)

    batch = EntityNormalizeBatch(entities=items)
    envelope = EntityNormalizeEnvelope(
        meeting_id=meeting.id,
        project_id=meeting.project_id,
        batch=batch,
    )
    return MeetingNormalizeExport(
        envelope=envelope,
        chunks=_chunk_items(items, chunk_size),
        entity_count=len(items),
    )
