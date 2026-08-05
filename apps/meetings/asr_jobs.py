"""Helpers for creating and resolving web-queued AsrRunJob rows."""

from __future__ import annotations

from django.db import IntegrityError, transaction

from apps.meetings.models import AsrRunJob


def get_active_asr_job_for_meeting(meeting) -> AsrRunJob | None:
    """Return the queued/running job for a meeting, if any."""
    return (
        AsrRunJob.objects.filter(
            meeting=meeting,
            status__in=[AsrRunJob.Status.QUEUED, AsrRunJob.Status.RUNNING],
        )
        .order_by("created_at")
        .first()
    )


def get_latest_asr_job_for_meeting(meeting) -> AsrRunJob | None:
    """Return the most recently created job for a meeting, if any."""
    return (
        AsrRunJob.objects.filter(meeting=meeting)
        .order_by("-created_at")
        .first()
    )


def create_queued_asr_job_for_meeting(
    meeting,
    *,
    requested_by=None,
    enable_diarization: bool | None = None,
) -> tuple[AsrRunJob, bool]:
    """
    Create a queued AsrRunJob for a meeting, or reuse an active one.

    Returns ``(job, created)``. Uses the DB unique constraint defensively so
    duplicate clicks do not raise 500s. Does not touch MeetingAnalysisState.
    """
    existing = get_active_asr_job_for_meeting(meeting)
    if existing is not None:
        return existing, False

    if enable_diarization is None:
        meta = meeting.pipeline_metadata or {}
        enable_diarization = bool(meta.get("enable_diarization", True))

    try:
        with transaction.atomic():
            job = AsrRunJob.objects.create(
                meeting=meeting,
                requested_by=requested_by,
                enable_diarization=bool(enable_diarization),
            )
        return job, True
    except IntegrityError:
        existing = get_active_asr_job_for_meeting(meeting)
        if existing is not None:
            return existing, False
        raise
