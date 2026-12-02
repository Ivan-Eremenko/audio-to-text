"""Helpers for creating and resolving MeetingSummaryRunJob rows."""

from __future__ import annotations

import logging

from django.conf import settings
from django.db import IntegrityError, transaction

from apps.analysis.models import MeetingSummaryRunJob
from apps.analysis.ner_models import normalize_requested_model_id
from apps.diarization.models import SpeakerTurn

logger = logging.getLogger(__name__)


class MeetingContextEnqueueDisabled(RuntimeError):
    """Kill-switch blocked creating a new meeting-context job."""


def disabled_project_ids() -> set[str]:
    raw = getattr(settings, "MEETING_CONTEXT_DISABLED_PROJECT_IDS", None) or []
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()]
    return {str(item).strip().lower() for item in raw if str(item).strip()}


def auto_enqueue_enabled() -> bool:
    return bool(getattr(settings, "MEETING_CONTEXT_AUTO_ENQUEUE", True))


def enqueue_block_reason(meeting) -> str | None:
    project_id = str(getattr(meeting, "project_id", "") or "").lower()
    if project_id and project_id in disabled_project_ids():
        return f"project {project_id} is listed in MEETING_CONTEXT_DISABLED_PROJECT_IDS"
    return None


def get_active_meeting_context_job_for_meeting(meeting) -> MeetingSummaryRunJob | None:
    return (
        MeetingSummaryRunJob.objects.filter(
            meeting=meeting,
            status__in=[
                MeetingSummaryRunJob.Status.QUEUED,
                MeetingSummaryRunJob.Status.RUNNING,
            ],
        )
        .order_by("created_at")
        .first()
    )


def get_latest_meeting_context_job_for_meeting(meeting) -> MeetingSummaryRunJob | None:
    return (
        MeetingSummaryRunJob.objects.filter(meeting=meeting)
        .order_by("-created_at")
        .first()
    )


def create_queued_meeting_context_job_for_meeting(
    meeting,
    *,
    requested_by=None,
    metadata: dict | None = None,
    allow_disabled: bool = False,
) -> tuple[MeetingSummaryRunJob, bool]:
    existing = get_active_meeting_context_job_for_meeting(meeting)
    if existing is not None:
        return existing, False

    blocked = None if allow_disabled else enqueue_block_reason(meeting)
    if blocked:
        raise MeetingContextEnqueueDisabled(blocked)

    payload = {**(metadata or {})}
    try:
        with transaction.atomic():
            job = MeetingSummaryRunJob.objects.create(
                meeting=meeting,
                requested_by=requested_by,
                metadata=payload,
            )
        return job, True
    except IntegrityError:
        existing = get_active_meeting_context_job_for_meeting(meeting)
        if existing is not None:
            return existing, False
        raise


def set_queued_job_model_id(
    job: MeetingSummaryRunJob,
    model_id: str | None,
) -> MeetingSummaryRunJob:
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


def maybe_auto_enqueue_meeting_context(meeting, *, reason: str, requested_by=None) -> None:
    """Best-effort enqueue after ASR/import. Never raises into the caller."""
    if not auto_enqueue_enabled():
        return
    if meeting is None:
        return
    try:
        if not SpeakerTurn.objects.filter(meeting=meeting).exists():
            return
        create_queued_meeting_context_job_for_meeting(
            meeting,
            requested_by=requested_by,
            metadata={"reason": reason},
        )
    except MeetingContextEnqueueDisabled as exc:
        logger.info("Skip meeting-context auto-enqueue: %s", exc)
    except Exception:  # noqa: BLE001
        logger.exception(
            "Failed to auto-enqueue MeetingSummaryRunJob for meeting %s",
            getattr(meeting, "pk", meeting),
        )
