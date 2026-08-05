"""Helpers for creating and resolving web-queued EntitySummaryRunJob rows."""

from __future__ import annotations

from collections.abc import Collection

from django.db import IntegrityError, transaction

from apps.analysis.entity_summary_export import normalize_entity_summary_categories
from apps.analysis.models import EntitySummaryRunJob
from apps.analysis.ner_models import normalize_requested_model_id


def get_active_entity_summary_job_for_meeting(meeting) -> EntitySummaryRunJob | None:
    """Return the queued/running job for a meeting, if any."""
    return (
        EntitySummaryRunJob.objects.filter(
            meeting=meeting,
            status__in=[
                EntitySummaryRunJob.Status.QUEUED,
                EntitySummaryRunJob.Status.RUNNING,
            ],
        )
        .order_by("created_at")
        .first()
    )


def get_latest_entity_summary_job_for_meeting(meeting) -> EntitySummaryRunJob | None:
    """Return the most recently created job for a meeting, if any."""
    return (
        EntitySummaryRunJob.objects.filter(meeting=meeting)
        .order_by("-created_at")
        .first()
    )


def create_queued_entity_summary_job_for_meeting(
    meeting,
    *,
    requested_by,
    categories: Collection[str] | None = None,
) -> tuple[EntitySummaryRunJob, bool]:
    """
    Create a queued EntitySummaryRunJob for a meeting, or reuse an active one.

    Returns ``(job, created)``. Uses the DB unique constraint defensively so
    duplicate clicks do not raise 500s. Does not touch MeetingAnalysisState.

    ``categories=None`` stores the product default category set on the job.
    """
    existing = get_active_entity_summary_job_for_meeting(meeting)
    if existing is not None:
        return existing, False

    resolved = normalize_entity_summary_categories(categories)
    metadata = {"categories": list(resolved)}

    try:
        with transaction.atomic():
            job = EntitySummaryRunJob.objects.create(
                meeting=meeting,
                requested_by=requested_by,
                metadata=metadata,
            )
        return job, True
    except IntegrityError:
        existing = get_active_entity_summary_job_for_meeting(meeting)
        if existing is not None:
            return existing, False
        raise


def set_queued_job_model_id(
    job: EntitySummaryRunJob,
    model_id: str | None,
) -> EntitySummaryRunJob:
    """Persist a UI-selected model override on a queued job."""
    requested = normalize_requested_model_id(model_id)
    meta = {**(job.metadata or {})}
    if requested:
        meta["requested_model_id"] = requested
    else:
        meta.pop("requested_model_id", None)
    if meta == (job.metadata or {}):
        return job
    job.metadata = meta
    job.save(update_fields=["metadata", "updated_at"])
    return job
