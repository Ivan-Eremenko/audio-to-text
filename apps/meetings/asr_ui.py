"""UI helpers for Web Run ASR / Retry / Process and Pipeline ASR next-steps."""

from __future__ import annotations

from django.db.models import Prefetch

from apps.analysis.services import sanitize_ner_error_message
from apps.diarization.models import SpeakerTurn
from apps.meetings.asr_jobs import (
    get_active_asr_job_for_meeting,
    get_latest_asr_job_for_meeting,
)
from apps.meetings.formatting import format_duration_label, format_rtf_label
from apps.meetings.models import AsrRunJob
from apps.projects.permissions import can_edit_meeting

PROCESS_ASR_JOB_LABEL = "Process ASR job"
ASR_CTRL_MESSAGE_TAG = "asr-ctrl"

ASR_CONFIRM_RUN = (
    "Run ASR for this meeting? Click Cancel if this was accidental."
)
ASR_CONFIRM_RETRY = (
    "Retry ASR for this meeting? Click Cancel if this was accidental."
)


def meeting_has_transcript(meeting) -> bool:
    """True when the meeting has at least one speaker turn."""
    annotated = getattr(meeting, "turn_count", None)
    if annotated is not None:
        return int(annotated) > 0
    return SpeakerTurn.objects.filter(meeting=meeting).exists()


def meeting_has_audio(meeting) -> bool:
    return bool((getattr(meeting, "audio_file_path", None) or "").strip())


def asr_action_label(*, latest_job: AsrRunJob | None) -> str | None:
    """Return Run/Retry label when a submit action should show."""
    if latest_job is not None and latest_job.status == AsrRunJob.Status.FAILED:
        return "Retry ASR"
    return "Run ASR"


def live_asr_confirm_message(*, latest_job: AsrRunJob | None) -> str:
    if latest_job is not None and latest_job.status == AsrRunJob.Status.FAILED:
        return ASR_CONFIRM_RETRY
    return ASR_CONFIRM_RUN


def _jobs_from_prefetch(meeting) -> list[AsrRunJob]:
    cache = getattr(meeting, "_prefetched_objects_cache", None)
    if cache and "asr_run_jobs" in cache:
        return list(meeting.asr_run_jobs.all())
    return []


def resolve_meeting_asr_jobs(meeting) -> tuple[AsrRunJob | None, AsrRunJob | None]:
    """
    Resolve active and latest AsrRunJob for a meeting.

    Prefers prefetched ``asr_run_jobs`` when present to avoid N+1 queries.
    """
    prefetched = _jobs_from_prefetch(meeting)
    if prefetched:
        active = next(
            (
                job
                for job in prefetched
                if job.status
                in {AsrRunJob.Status.QUEUED, AsrRunJob.Status.RUNNING}
            ),
            None,
        )
        latest = prefetched[0]
        return active, latest

    return (
        get_active_asr_job_for_meeting(meeting),
        get_latest_asr_job_for_meeting(meeting),
    )


def annotate_meeting_asr_actions(user, meeting) -> None:
    """Attach ASR panel / chip fields for templates."""
    can_run = can_edit_meeting(user, meeting)
    has_transcript = meeting_has_transcript(meeting)
    has_audio = meeting_has_audio(meeting)
    active_job, latest_job = resolve_meeting_asr_jobs(meeting)
    has_active_job = active_job is not None

    meeting.can_run_asr = can_run
    meeting.has_transcript = has_transcript
    meeting.has_audio = has_audio
    meeting.active_asr_job = active_job
    meeting.latest_asr_job = latest_job
    meeting.has_active_asr_job = has_active_job
    meeting.asr_job_status = active_job.status if active_job else (
        latest_job.status if latest_job else ""
    )
    meeting.asr_job_status_label = (
        active_job.get_status_display()
        if active_job
        else (latest_job.get_status_display() if latest_job else "")
    )

    show_run = bool(
        can_run
        and has_audio
        and not has_transcript
        and not has_active_job
    )
    meeting.show_run_asr_button = show_run
    meeting.asr_action_label = (
        asr_action_label(latest_job=latest_job) if show_run else None
    )
    meeting.live_asr_confirm_message = (
        live_asr_confirm_message(latest_job=latest_job) if show_run else ""
    )
    meeting.show_process_asr_job_button = bool(
        can_run
        and active_job is not None
        and active_job.status == AsrRunJob.Status.QUEUED
    )
    meeting.process_asr_job_label = (
        PROCESS_ASR_JOB_LABEL if meeting.show_process_asr_job_button else None
    )

    # Panel for editors while waiting on ASR; viewers get chips only.
    meeting.show_asr_panel = bool(
        not has_transcript
        and (
            has_audio
            or active_job is not None
            or (
                latest_job is not None
                and latest_job.status == AsrRunJob.Status.FAILED
            )
        )
        and can_run
    )

    # Chip visibility: active/failed jobs, or audio stub without transcript.
    chip_job = active_job or (
        latest_job
        if latest_job is not None
        and latest_job.status == AsrRunJob.Status.FAILED
        else None
    )
    meeting.asr_chip_label = ""
    if chip_job is not None:
        meeting.asr_chip_label = f"ASR {chip_job.get_status_display()}"
        meeting.asr_chip_status = chip_job.status
    elif not has_transcript and has_audio:
        meeting.asr_chip_label = "ASR pending"
        meeting.asr_chip_status = "pending"
    else:
        meeting.asr_chip_status = ""

    meeting.asr_job_error = ""
    if (
        latest_job is not None
        and latest_job.status == AsrRunJob.Status.FAILED
        and latest_job.error_message
    ):
        meeting.asr_job_error = sanitize_ner_error_message(latest_job.error_message)

    meeting.asr_duration_sec = None
    meeting.asr_duration_label = ""
    meeting.asr_rtf = None
    meeting.asr_rtf_label = ""
    meeting.asr_timing_label = ""
    timing_job = None
    if latest_job is not None and latest_job.status == AsrRunJob.Status.SUCCEEDED:
        timing_job = latest_job
    elif (
        latest_job is not None
        and latest_job.status == AsrRunJob.Status.FAILED
        and isinstance(latest_job.metadata, dict)
        and (
            latest_job.metadata.get("transcription_time_s") is not None
            or latest_job.metadata.get("duration_sec") is not None
        )
    ):
        timing_job = latest_job
    if timing_job is not None:
        meta = timing_job.metadata or {}
        duration = meta.get("transcription_time_s")
        if duration is None:
            duration = meta.get("duration_sec")
        try:
            if duration is not None:
                meeting.asr_duration_sec = float(duration)
                meeting.asr_duration_label = format_duration_label(meeting.asr_duration_sec)
        except (TypeError, ValueError):
            meeting.asr_duration_sec = None
            meeting.asr_duration_label = ""
        try:
            if meta.get("rtf") is not None:
                meeting.asr_rtf = float(meta["rtf"])
                meeting.asr_rtf_label = format_rtf_label(meeting.asr_rtf)
        except (TypeError, ValueError):
            meeting.asr_rtf = None
            meeting.asr_rtf_label = ""
        if meeting.asr_duration_label and meeting.asr_rtf_label:
            meeting.asr_timing_label = (
                f"{meeting.asr_duration_label} · {meeting.asr_rtf_label}"
            )
        else:
            meeting.asr_timing_label = meeting.asr_duration_label


def asr_run_jobs_prefetch() -> Prefetch:
    """Prefetch recent AsrRunJob rows newest-first for annotations."""
    return Prefetch(
        "asr_run_jobs",
        queryset=AsrRunJob.objects.order_by("-created_at"),
    )


def suppress_ner_ctas_without_transcript(meeting) -> None:
    """Hide misleading NER CTAs on audio stubs that have no transcript yet."""
    if meeting_has_transcript(meeting):
        return
    meeting.show_live_ner_button = False
    meeting.show_process_ner_job_button = False
    meeting.live_ner_action_label = None
    meeting.process_ner_job_label = None
    meeting.can_queue_live_ner = False
