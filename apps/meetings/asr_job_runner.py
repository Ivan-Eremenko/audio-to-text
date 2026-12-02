"""Claim and execute queued AsrRunJob rows (shared by CLI and web)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from django.db import transaction

from apps.meetings.asr_executor import (
    AsrExecutorError,
    AsrExecutorResult,
    run_asr_for_meeting,
)
from apps.meetings.models import AsrRunJob

AsrExecutorFn = Callable[..., AsrExecutorResult]


@dataclass(frozen=True)
class AsrJobBatchResult:
    claimed: int
    succeeded: int
    failed: int
    jobs: tuple[AsrRunJob, ...] = ()


def claim_next_queued_job(*, meeting=None) -> AsrRunJob | None:
    """
    Atomically claim the oldest queued AsrRunJob.

    When ``meeting`` is set, only that meeting's queue is considered.
    Execution happens outside this transaction so ASR work does not hold locks.
    """
    with transaction.atomic():
        qs = (
            AsrRunJob.objects.select_for_update()
            .filter(status=AsrRunJob.Status.QUEUED)
            .order_by("created_at", "id")
        )
        if meeting is not None:
            qs = qs.filter(meeting_id=meeting.pk)
        job = qs.first()
        if job is None:
            return None
        if job.status != AsrRunJob.Status.QUEUED:
            return None
        job.mark_running()
    return AsrRunJob.objects.select_related("meeting").get(pk=job.pk)


def claim_queued_job(job: AsrRunJob) -> AsrRunJob | None:
    """Atomically claim this queued job if it is still queued."""
    with transaction.atomic():
        locked = (
            AsrRunJob.objects.select_for_update()
            .filter(pk=job.pk, status=AsrRunJob.Status.QUEUED)
            .first()
        )
        if locked is None:
            return None
        locked.mark_running()
    return AsrRunJob.objects.select_related("meeting").get(pk=locked.pk)


def _metadata_from_executor(outcome: AsrExecutorResult) -> dict:
    meta = outcome.metadata
    payload: dict = {
        "audio_file_path": meta.audio_file_path,
        "transcript_json_path": meta.transcript_json_path,
        "asr_model": meta.asr_model,
        "duration_s": meta.duration_s,
        "transcription_time_s": meta.transcription_time_s,
        "rtf": meta.rtf,
        "enable_diarization": meta.enable_diarization,
        "diarization_status": meta.diarization_status,
        "force": meta.force,
        "segments_created": outcome.import_result.segments_created,
        "turns_created": outcome.import_result.turns_created,
    }
    return payload


def _failure_metadata(job: AsrRunJob, *, stage: str) -> dict:
    return {
        "asr_run_job_id": str(job.id),
        "stage": stage,
        "enable_diarization": job.enable_diarization,
    }


def fail_asr_job(job: AsrRunJob, exc: BaseException) -> AsrRunJob:
    """Mark job failed; do not rewrite MeetingAnalysisState ner_status."""
    stage = "executor" if isinstance(exc, AsrExecutorError) else "job_runner"
    fail_meta = _failure_metadata(job, stage=stage)
    job.mark_failed(exc, metadata=fail_meta)
    job.refresh_from_db()
    return job


def execute_claimed_asr_job(
    job: AsrRunJob,
    *,
    executor: AsrExecutorFn | None = None,
) -> tuple[bool, AsrRunJob]:
    """
    Execute a job that is already marked running.

    Returns ``(succeeded, job)`` with a refreshed job row.
    Injectable ``executor`` keeps tests free of Whisper. When omitted, uses
    module-level ``run_asr_for_meeting`` (monkeypatch-friendly).
    """
    run = executor if executor is not None else run_asr_for_meeting
    try:
        outcome = run(
            job.meeting,
            enable_diarization=job.enable_diarization,
        )
    except Exception as exc:  # noqa: BLE001 - convert to terminal job failure
        return False, fail_asr_job(job, exc)

    executor_metadata = _metadata_from_executor(outcome)
    executor_metadata["asr_run_job_id"] = str(job.id)
    job.mark_succeeded(metadata=executor_metadata)
    job.refresh_from_db()
    if outcome.import_result.turns_created > 0:
        from apps.analysis.meeting_context_jobs import maybe_auto_enqueue_meeting_context

        maybe_auto_enqueue_meeting_context(job.meeting, reason="asr_succeeded")
    return True, job


def process_queued_asr_jobs(
    *,
    limit: int = 1,
    meeting=None,
    executor: AsrExecutorFn | None = None,
) -> AsrJobBatchResult:
    """Claim and execute up to ``limit`` queued jobs."""
    if limit < 1:
        raise ValueError("limit must be >= 1")

    claimed = 0
    succeeded = 0
    failed = 0
    jobs: list[AsrRunJob] = []

    for _ in range(limit):
        job = claim_next_queued_job(meeting=meeting)
        if job is None:
            break
        claimed += 1
        ok, job = execute_claimed_asr_job(job, executor=executor)
        jobs.append(job)
        if ok:
            succeeded += 1
        else:
            failed += 1

    return AsrJobBatchResult(
        claimed=claimed,
        succeeded=succeeded,
        failed=failed,
        jobs=tuple(jobs),
    )
