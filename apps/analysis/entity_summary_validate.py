"""Validate EntitySummary LLM response against the request chunk."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

from src.contracts.entity_summary import (
    RELATION_TYPES,
    EntitySummaryInputItem,
    EntitySummaryOutputItem,
)

TripleKey = tuple[UUID, UUID | None]
NameSpeakerKey = tuple[str, UUID | None]


@dataclass(frozen=True)
class ValidateIssue:
    code: str
    message: str
    group_id: UUID | None = None


@dataclass
class ValidatedEntitySummaryResult:
    ok: bool
    items: list[EntitySummaryOutputItem] = field(default_factory=list)
    issues: list[ValidateIssue] = field(default_factory=list)


def _triple_key(
    entity_id: UUID,
    meeting_speaker_id: UUID | None,
) -> TripleKey:
    return (entity_id, meeting_speaker_id)


def _name_speaker_key(
    canonical_name: str,
    meeting_speaker_id: UUID | None,
) -> NameSpeakerKey:
    return (canonical_name.strip().casefold(), meeting_speaker_id)


def _with_request_identity(
    response_item: EntitySummaryOutputItem,
    request_item: EntitySummaryInputItem,
) -> EntitySummaryOutputItem:
    """Trust request for all identity fields; keep LLM content fields."""
    return response_item.model_copy(
        update={
            "group_id": request_item.group_id,
            "entity_id": request_item.entity_id,
            "meeting_speaker_id": request_item.meeting_speaker_id,
            "canonical_name": request_item.canonical_name,
            "category": request_item.category,
            "speaker_label": request_item.speaker_label,
        }
    )


def _align_unique(
    request_items: list[EntitySummaryInputItem],
    response_items: list[EntitySummaryOutputItem],
    request_key_fn,
    response_key_fn,
) -> dict[UUID, EntitySummaryOutputItem] | None:
    request_by_key: dict = {}
    for item in request_items:
        key = request_key_fn(item)
        if key in request_by_key:
            return None
        request_by_key[key] = item

    response_by_key: dict = {}
    for item in response_items:
        key = response_key_fn(item)
        if key in response_by_key:
            return None
        response_by_key[key] = item

    if set(request_by_key) != set(response_by_key):
        return None

    return {
        request_item.group_id: _with_request_identity(response_by_key[key], request_item)
        for key, request_item in request_by_key.items()
    }


def _align_by_group_id(
    request_items: list[EntitySummaryInputItem],
    response_items: list[EntitySummaryOutputItem],
) -> dict[UUID, EntitySummaryOutputItem] | None:
    return _align_unique(
        request_items,
        response_items,
        request_key_fn=lambda item: item.group_id,
        response_key_fn=lambda item: item.group_id,
    )


def _align_by_triple(
    request_items: list[EntitySummaryInputItem],
    response_items: list[EntitySummaryOutputItem],
) -> dict[UUID, EntitySummaryOutputItem] | None:
    """Remap via (entity_id, meeting_speaker_id) when group_id UUIDs are corrupted."""
    return _align_unique(
        request_items,
        response_items,
        request_key_fn=lambda item: _triple_key(item.entity_id, item.meeting_speaker_id),
        response_key_fn=lambda item: _triple_key(item.entity_id, item.meeting_speaker_id),
    )


def _align_by_name_speaker(
    request_items: list[EntitySummaryInputItem],
    response_items: list[EntitySummaryOutputItem],
) -> dict[UUID, EntitySummaryOutputItem] | None:
    """Remap via (canonical_name, speaker) when entity/group UUIDs are corrupted."""
    return _align_unique(
        request_items,
        response_items,
        request_key_fn=lambda item: _name_speaker_key(
            item.canonical_name, item.meeting_speaker_id
        ),
        response_key_fn=lambda item: _name_speaker_key(
            item.canonical_name, item.meeting_speaker_id
        ),
    )


def _align_by_position(
    request_items: list[EntitySummaryInputItem],
    response_items: list[EntitySummaryOutputItem],
) -> dict[UUID, EntitySummaryOutputItem] | None:
    """Last resort: same order, and canonical_name still matches at each index."""
    if len(request_items) != len(response_items):
        return None
    for request_item, response_item in zip(request_items, response_items):
        if (
            request_item.canonical_name.strip().casefold()
            != response_item.canonical_name.strip().casefold()
        ):
            return None
    return {
        request_item.group_id: _with_request_identity(response_item, request_item)
        for request_item, response_item in zip(request_items, response_items)
    }


def _group_id_mismatch_issues(
    request_items: list[EntitySummaryInputItem],
    response_items: list[EntitySummaryOutputItem],
) -> list[ValidateIssue]:
    request_ids = {item.group_id for item in request_items}
    response_ids = {item.group_id for item in response_items}
    issues: list[ValidateIssue] = []
    for group_id in sorted(request_ids - response_ids, key=str):
        issues.append(
            ValidateIssue(
                code="missing_group_id",
                message=f"response missing group_id {group_id}",
                group_id=group_id,
            )
        )
    for group_id in sorted(response_ids - request_ids, key=str):
        issues.append(
            ValidateIssue(
                code="extra_group_id",
                message=f"response has unexpected group_id {group_id}",
                group_id=group_id,
            )
        )
    return issues


def _collapse_duplicate_group_ids(
    response_items: list[EntitySummaryOutputItem],
) -> list[EntitySummaryOutputItem]:
    """
    Local models sometimes emit one row per mention instead of one per group.

    Keep first-seen order; merge later duplicates into the first row for that
    group_id (union source_mention_ids, append distinct summary_text).
    """
    ordered_ids: list[UUID] = []
    by_id: dict[UUID, EntitySummaryOutputItem] = {}
    for item in response_items:
        existing = by_id.get(item.group_id)
        if existing is None:
            ordered_ids.append(item.group_id)
            by_id[item.group_id] = item
            continue

        summaries: list[str] = []
        for text in (existing.summary_text, item.summary_text):
            stripped = text.strip()
            if stripped and stripped not in summaries:
                summaries.append(stripped)
        mention_ids = list(
            dict.fromkeys([*existing.source_mention_ids, *item.source_mention_ids])
        )
        by_id[item.group_id] = existing.model_copy(
            update={
                "summary_text": " ".join(summaries) if summaries else existing.summary_text,
                "source_mention_ids": mention_ids,
            }
        )
    return [by_id[group_id] for group_id in ordered_ids]


def _resolve_source_mention_ids(
    request_item: EntitySummaryInputItem,
    response_item: EntitySummaryOutputItem,
) -> list[UUID]:
    """
    Keep only mention ids from the export; if none remain, use all request mentions.

    Local models frequently corrupt mention UUIDs; summaries remain useful without
    fail-closing the whole chunk for that.
    """
    allowed = [ref.mention_id for ref in request_item.mentions]
    allowed_set = set(allowed)
    kept = [mid for mid in response_item.source_mention_ids if mid in allowed_set]
    return kept or allowed


def validate_entity_summary_response(
    request_items: list[EntitySummaryInputItem],
    response_items: list[EntitySummaryOutputItem],
) -> ValidatedEntitySummaryResult:
    """
    Fail-closed semantic checks before any DB write.

    Local LLMs often corrupt UUID identity fields. After rows are aligned, identity
    is always restored from the request. The model is authoritative only for
    summary_text and relation_type (plus optional valid source_mention_ids).

    Rejects the whole chunk on count/alignment failure, empty summary_text, or
    invalid relation_type. Duplicate group_id rows are collapsed before the count
    check (one-row-per-mention is a common local-model failure mode).
    """
    issues: list[ValidateIssue] = []
    collapsed = _collapse_duplicate_group_ids(response_items)

    if len(collapsed) != len(request_items):
        issues.append(
            ValidateIssue(
                code="count_mismatch",
                message=(
                    f"response has {len(collapsed)} items, "
                    f"request had {len(request_items)}"
                    + (
                        f" (collapsed from {len(response_items)} raw rows)"
                        if len(collapsed) != len(response_items)
                        else ""
                    )
                ),
            )
        )
        return ValidatedEntitySummaryResult(ok=False, issues=issues)

    response_by_id = (
        _align_by_group_id(request_items, collapsed)
        or _align_by_triple(request_items, collapsed)
        or _align_by_name_speaker(request_items, collapsed)
        or _align_by_position(request_items, collapsed)
    )
    if response_by_id is None:
        return ValidatedEntitySummaryResult(
            ok=False,
            issues=_group_id_mismatch_issues(request_items, collapsed),
        )

    ordered: list[EntitySummaryOutputItem] = []
    for request_item in request_items:
        response_item = response_by_id[request_item.group_id]
        item_ok = True

        summary_text = response_item.summary_text.strip()
        if not summary_text:
            item_ok = False
            issues.append(
                ValidateIssue(
                    code="empty_summary_text",
                    message=f"empty summary_text for {request_item.group_id}",
                    group_id=request_item.group_id,
                )
            )

        if response_item.relation_type not in RELATION_TYPES:
            item_ok = False
            issues.append(
                ValidateIssue(
                    code="invalid_relation_type",
                    message=(
                        f"invalid relation_type {response_item.relation_type!r} "
                        f"for {request_item.group_id}"
                    ),
                    group_id=request_item.group_id,
                )
            )

        if not item_ok:
            continue

        ordered.append(
            response_item.model_copy(
                update={
                    "summary_text": summary_text,
                    "source_mention_ids": _resolve_source_mention_ids(
                        request_item, response_item
                    ),
                    "canonical_name": request_item.canonical_name,
                    "speaker_label": request_item.speaker_label,
                }
            )
        )

    if issues:
        return ValidatedEntitySummaryResult(ok=False, issues=issues)
    return ValidatedEntitySummaryResult(ok=True, items=ordered)
