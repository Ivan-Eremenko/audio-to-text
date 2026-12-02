"""Apply validated EntitySummary LLM output to the database."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from uuid import UUID

from django.db import transaction
from django.utils import timezone

from apps.analysis.entity_summary_export import normalize_entity_summary_categories
from apps.analysis.models import EntitySummary
from apps.analysis.services import get_or_create_analysis_state
from src.contracts.entity_summary import EntitySummaryInputItem, EntitySummaryOutputItem


def _enqueue_embeddings_after_commit(project_id: UUID) -> None:
    from apps.analysis.entity_embedding_jobs import enqueue_after_summary_apply

    enqueue_after_summary_apply(project_id)


@dataclass
class ApplyEntitySummaryResult:
    created: int = 0
    dry_run: bool = False
    group_ids: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)


def _source_refs_for_item(
    request_item: EntitySummaryInputItem,
    source_mention_ids: list[UUID],
) -> list[dict]:
    wanted = set(source_mention_ids) if source_mention_ids else {
        ref.mention_id for ref in request_item.mentions
    }
    refs: list[dict] = []
    for mention_ref in request_item.mentions:
        if mention_ref.mention_id not in wanted:
            continue
        refs.append(
            {
                "mention_id": str(mention_ref.mention_id),
                "turn_id": str(mention_ref.turn_id) if mention_ref.turn_id else None,
                "source_turn_id": mention_ref.source_turn_id or "",
                "start_s": mention_ref.start_s,
            }
        )
    return refs


def apply_entity_summaries(
    meeting,
    validated_items: list[EntitySummaryOutputItem],
    items_by_group_id: dict[UUID, EntitySummaryInputItem],
    *,
    dry_run: bool = False,
    model_id: str = "",
    categories: Collection[str] | None = None,
) -> ApplyEntitySummaryResult:
    """
    Replace EntitySummary rows for the selected categories only.

    Does **not** create or modify MeetingSummary (ADR-009).
    Soft-stales ContradictionCandidate pairs that reference replaced summaries
    before delete (SET_NULL keeps position IDs for audit).
    Summaries whose entity.category is outside ``categories`` are left intact.
    """
    resolved = normalize_entity_summary_categories(categories)
    result = ApplyEntitySummaryResult(dry_run=dry_run, categories=list(resolved))
    result.created = len(validated_items)
    result.group_ids = [str(item.group_id) for item in validated_items]

    if dry_run:
        return result

    rows: list[EntitySummary] = []
    for item in validated_items:
        request_item = items_by_group_id[item.group_id]
        rows.append(
            EntitySummary(
                meeting=meeting,
                meeting_speaker_id=item.meeting_speaker_id,
                entity_id=item.entity_id,
                summary_text=item.summary_text,
                relation_type=item.relation_type,
                source_refs=_source_refs_for_item(request_item, item.source_mention_ids),
            )
        )

    with transaction.atomic():
        if resolved:
            EntitySummary.objects.filter(
                meeting=meeting,
                entity__category__in=list(resolved),
            ).delete()
        EntitySummary.objects.bulk_create(rows)

        total_count = EntitySummary.objects.filter(meeting=meeting).count()
        state = get_or_create_analysis_state(meeting)
        metadata = {**(state.metadata or {})}
        metadata["analytics_status"] = "entity_summaries_generated"
        metadata["analytics_stale"] = False
        metadata["last_analytics_triggered_at"] = timezone.now().isoformat()
        metadata["entity_summaries_count"] = total_count
        if model_id:
            metadata["entity_summary_model_id"] = model_id
        # Do not set meeting_summary_id from LLM path.
        state.metadata = metadata
        state.save(update_fields=["metadata", "updated_at"])

        project_id = meeting.project_id
        transaction.on_commit(
            lambda: _enqueue_embeddings_after_commit(project_id)
        )

    return result
