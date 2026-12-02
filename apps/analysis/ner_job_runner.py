"""Claim and execute queued NerRunJob rows (shared by CLI and web)."""

from __future__ import annotations

from dataclasses import dataclass

from django.db import transaction

from apps.analysis.models import NerRunJob
from apps.analysis.ner_executor import (
    LiveNerExecutorError,
    LiveNerExecutorResult,
    run_live_ner_for_meeting,
)
from apps.analysis.services import finish_ner_run, record_ner_run_timing, start_ner_run


@dataclass(frozen=True)
class NerJobBatchResult:
    claimed: int
    succeeded: int
    failed: int
    jobs: tuple[NerRunJob, ...] = ()


def claim_next_queued_job(*, meeting=None) -> NerRunJob | None:
    """
    Atomically claim the oldest queued NerRunJob.

    When ``meeting`` is set, only that meeting's queue is considered.
    Execution happens outside this transaction so LLM work does not hold locks.
    """
    with transaction.atomic():
        qs = (
            NerRunJob.objects.select_for_update()
            .filter(status=NerRunJob.Status.QUEUED)
            .order_by("created_at", "id")
        )
        if meeting is not None:
            qs = qs.filter(meeting_id=meeting.pk)
        job = qs.first()
        if job is None:
            return None
        if job.status != NerRunJob.Status.QUEUED:
            return None
        job.mark_running()
    return NerRunJob.objects.select_related("meeting").get(pk=job.pk)


def claim_queued_job(job: NerRunJob) -> NerRunJob | None:
    """Atomically claim this queued job if it is still queued."""
    with transaction.atomic():
        locked = (
            NerRunJob.objects.select_for_update()
            .filter(pk=job.pk, status=NerRunJob.Status.QUEUED)
            .first()
        )
        if locked is None:
            return None
        locked.mark_running()
    return NerRunJob.objects.select_related("meeting").get(pk=locked.pk)


def _metadata_from_executor(outcome: LiveNerExecutorResult) -> dict:
    meta = outcome.metadata
    payload: dict = {
        "chunks_total": meta.chunks_total,
        "chunks_processed": meta.chunks_processed,
        "experiment_id": meta.experiment_id,
        "prompt_version": meta.prompt_version,
        "model_id": meta.model_id,
        "context_window": meta.context_window,
        "context_mode": meta.context_mode,
        "history_full_threshold": meta.history_full_threshold,
        "history_recent_full": meta.history_recent_full,
        "summary_used": meta.summary_used,
        "limit_turns": meta.limit_turns,
        "failed_chunks": meta.failed_chunks,
        "latency_sec": meta.latency_sec,
    }
    if meta.prompt_tokens is not None:
        payload["prompt_tokens"] = meta.prompt_tokens
    if meta.completion_tokens is not None:
        payload["completion_tokens"] = meta.completion_tokens
    if meta.total_tokens is not None:
        payload["total_tokens"] = meta.total_tokens
    return payload


def _failure_metadata(job: NerRunJob, *, stage: str) -> dict:
    payload = {
        "ner_run_job_id": str(job.id),
        "stage": stage,
        "experiment_id": job.experiment_id,
        "context_window": job.context_window,
        "context_mode": job.context_mode,
        "history_full_threshold": job.history_full_threshold,
        "history_recent_full": job.history_recent_full,
        "limit_turns": job.limit_turns,
    }
    requested = _requested_model_id(job)
    if requested:
        payload["requested_model_id"] = requested
    return payload


def _requested_model_id(job: NerRunJob) -> str | None:
    meta = job.metadata if isinstance(job.metadata, dict) else {}
    value = meta.get("requested_model_id")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def fail_ner_job(job: NerRunJob, exc: BaseException) -> NerRunJob:
    """Mark job and meeting as failed; return the refreshed job."""
    stage = "executor" if isinstance(exc, LiveNerExecutorError) else "job_runner"
    fail_meta = _failure_metadata(job, stage=stage)
    job.mark_failed(exc, metadata=fail_meta)
    finish_ner_run(
        job.meeting,
        success=False,
        exc_or_code=exc,
        metadata=fail_meta,
    )
    job.refresh_from_db()
    return job


def execute_claimed_ner_job(job: NerRunJob) -> tuple[bool, NerRunJob]:
    """
    Execute a job that is already marked running.

    Returns ``(succeeded, job)`` with a refreshed job row.
    """
    meeting = job.meeting
    requested_model_id = _requested_model_id(job)
    start_metadata = {
        "ner_run_job_id": str(job.id),
        "experiment_id": job.experiment_id,
        "context_window": job.context_window,
        "context_mode": job.context_mode,
        "history_full_threshold": job.history_full_threshold,
        "history_recent_full": job.history_recent_full,
        "limit_turns": job.limit_turns,
        "stage": "job_runner",
    }
    if requested_model_id:
        start_metadata["requested_model_id"] = requested_model_id

    try:
        start_ner_run(
            meeting,
            pipeline_version=job.pipeline_version,
            review_threshold=job.review_threshold,
            metadata=start_metadata,
        )
        outcome = run_live_ner_for_meeting(
            meeting,
            experiment_id=job.experiment_id,
            pipeline_version=job.pipeline_version,
            review_threshold=job.review_threshold,
            context_window=job.context_window,
            context_mode=job.context_mode,
            history_full_threshold=job.history_full_threshold,
            history_recent_full=job.history_recent_full,
            limit_turns=job.limit_turns,
            model_id=requested_model_id,
            allow_running=True,
        )
    except Exception as exc:  # noqa: BLE001 - convert to terminal job/meeting failure
        return False, fail_ner_job(job, exc)

    executor_metadata = _metadata_from_executor(outcome)
    executor_metadata["ner_run_job_id"] = str(job.id)
    if requested_model_id:
        executor_metadata["requested_model_id"] = requested_model_id
    job.mark_succeeded(result=outcome.run, metadata=executor_metadata)
    job.refresh_from_db()
    record_ner_run_timing(
        meeting,
        duration_sec=(job.metadata or {}).get("duration_sec"),
        latency_sec=(job.metadata or {}).get("latency_sec"),
    )
    return True, job


def process_queued_ner_jobs(
    *,
    limit: int = 1,
    meeting=None,
) -> NerJobBatchResult:
    """Claim and execute up to ``limit`` queued jobs."""
    if limit < 1:
        raise ValueError("limit must be >= 1")

    claimed = 0
    succeeded = 0
    failed = 0
    jobs: list[NerRunJob] = []

    for _ in range(limit):
        job = claim_next_queued_job(meeting=meeting)
        if job is None:
            break
        claimed += 1
        ok, job = execute_claimed_ner_job(job)
        jobs.append(job)
        if ok:
            succeeded += 1
        else:
            failed += 1

    return NerJobBatchResult(
        claimed=claimed,
        succeeded=succeeded,
        failed=failed,
        jobs=tuple(jobs),
    )
