"""Helpers for creating and resolving web-queued NerRunJob rows."""

from __future__ import annotations

from django.db import IntegrityError, transaction

from apps.analysis.models import NerRunJob


def get_active_ner_job_for_meeting(meeting) -> NerRunJob | None:
    """Return the queued/running job for a meeting, if any."""
    return (
        NerRunJob.objects.filter(
            meeting=meeting,
            status__in=[NerRunJob.Status.QUEUED, NerRunJob.Status.RUNNING],
        )
        .order_by("created_at")
        .first()
    )


def get_latest_ner_job_for_meeting(meeting) -> NerRunJob | None:
    """Return the most recently created job for a meeting, if any."""
    return (
        NerRunJob.objects.filter(meeting=meeting)
        .order_by("-created_at")
        .first()
    )


def create_queued_ner_job_for_meeting(
    meeting,
    *,
    requested_by,
) -> tuple[NerRunJob, bool]:
    """
    Create a queued NerRunJob for a meeting, or reuse an active one.

    Returns ``(job, created)``. Uses the DB unique constraint defensively so
    duplicate clicks do not raise 500s. Does not touch MeetingAnalysisState.
    """
    existing = get_active_ner_job_for_meeting(meeting)
    if existing is not None:
        return existing, False

    try:
        with transaction.atomic():
            job = NerRunJob.objects.create(
                meeting=meeting,
                requested_by=requested_by,
            )
        return job, True
    except IntegrityError:
        existing = get_active_ner_job_for_meeting(meeting)
        if existing is not None:
            return existing, False
        raise


def set_queued_ner_job_model_id(job: NerRunJob, model_id: str | None) -> NerRunJob:
    """Persist a UI-selected model override on a queued job."""
    from apps.analysis.ner_models import normalize_requested_model_id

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
