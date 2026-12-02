"""Claim and execute queued MeetingSummaryRunJob rows."""

from __future__ import annotations

from dataclasses import dataclass

from django.db import transaction

from apps.analysis.meeting_context_jobs import get_active_meeting_context_job_for_meeting
from apps.analysis.meeting_context_pipeline import run_meeting_context
from apps.analysis.models import MeetingSummaryRunJob
from src.embeddings.provider import EmbeddingProvider
from src.llm.providers.base import LLMProvider


@dataclass(frozen=True)
class MeetingContextJobBatchResult:
    claimed: int
    succeeded: int
    failed: int
    jobs: tuple[MeetingSummaryRunJob, ...] = ()


def claim_next_queued_job(*, meeting=None) -> MeetingSummaryRunJob | None:
    with transaction.atomic():
        qs = (
            MeetingSummaryRunJob.objects.select_for_update()
            .filter(status=MeetingSummaryRunJob.Status.QUEUED)
            .order_by("created_at", "id")
        )
        if meeting is not None:
            qs = qs.filter(meeting_id=meeting.pk)
        job = qs.first()
        if job is None:
            return None
        job.mark_running()
    return MeetingSummaryRunJob.objects.select_related("meeting").get(pk=job.pk)


def claim_queued_job(job: MeetingSummaryRunJob) -> MeetingSummaryRunJob | None:
    with transaction.atomic():
        locked = (
            MeetingSummaryRunJob.objects.select_for_update()
            .filter(pk=job.pk, status=MeetingSummaryRunJob.Status.QUEUED)
            .first()
        )
        if locked is None:
            return None
        locked.mark_running()
    return MeetingSummaryRunJob.objects.select_related("meeting").get(pk=locked.pk)


def _requested_model_id(job: MeetingSummaryRunJob) -> str | None:
    meta = job.metadata if isinstance(job.metadata, dict) else {}
    value = meta.get("requested_model_id")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _progress_callback(job: MeetingSummaryRunJob):
    def _on_progress(*, chunks_processed: int, chunks_total: int, stage: str = "") -> None:
        job.chunks_processed = int(chunks_processed or 0)
        job.chunks_total = int(chunks_total or 0)
        meta = {**(job.metadata or {})}
        if stage:
            meta["stage"] = stage
        job.metadata = meta
        job.save(
            update_fields=["chunks_processed", "chunks_total", "metadata", "updated_at"]
        )

    return _on_progress


def fail_meeting_context_job(
    job: MeetingSummaryRunJob,
    exc_or_message,
    *,
    metadata: dict | None = None,
) -> MeetingSummaryRunJob:
    fail_meta = {
        "meeting_context_run_job_id": str(job.id),
        "stage": (job.metadata or {}).get("stage") or "job_runner",
        **(metadata or {}),
    }
    requested = _requested_model_id(job)
    if requested:
        fail_meta["requested_model_id"] = requested
    job.mark_failed(exc_or_message, metadata=fail_meta)
    job.refresh_from_db()
    return job


def execute_claimed_meeting_context_job(
    job: MeetingSummaryRunJob,
    *,
    provider: LLMProvider | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> tuple[bool, MeetingSummaryRunJob]:
    requested_model_id = _requested_model_id(job)
    try:
        result = run_meeting_context(
            job.meeting,
            apply=True,
            model=requested_model_id,
            provider=provider,
            embedding_provider=embedding_provider,
            on_progress=_progress_callback(job),
        )
    except Exception as exc:  # noqa: BLE001
        return False, fail_meeting_context_job(job, exc)

    meta = {
        "meeting_context_run_job_id": str(job.id),
        "turn_count": result.turn_count,
        "chunk_count": result.chunk_count,
        "model_id": result.model_id,
        "dry_run": result.dry_run,
        "chunks_total": result.chunk_count,
        "chunks_processed": result.chunk_count if result.ok else job.chunks_processed,
        "stage": result.stage,
        "hash_skip": result.hash_skip,
        "embed_only": result.embed_only,
        "embedded": result.embedded,
    }
    if result.duration_sec is not None:
        meta["duration_sec"] = result.duration_sec
    if result.duration_label:
        meta["duration_label"] = result.duration_label
    if requested_model_id:
        meta["requested_model_id"] = requested_model_id

    if not result.ok:
        error = result.error or "Meeting context pipeline failed"
        if result.issues:
            error = f"{error}; " + "; ".join(result.issues[:5])
        return False, fail_meeting_context_job(job, error, metadata=meta)

    job.mark_succeeded(metadata=meta)
    job.refresh_from_db()
    return True, job


def process_queued_meeting_context_jobs(
    *,
    limit: int = 1,
    meeting=None,
    provider: LLMProvider | None = None,
    embedding_provider: EmbeddingProvider | None = None,
) -> MeetingContextJobBatchResult:
    if limit < 1:
        raise ValueError("limit must be >= 1")

    claimed = 0
    succeeded = 0
    failed = 0
    jobs: list[MeetingSummaryRunJob] = []

    for _ in range(limit):
        job = claim_next_queued_job(meeting=meeting)
        if job is None:
            if meeting is not None:
                active = get_active_meeting_context_job_for_meeting(meeting)
                if active is not None and active.status == active.Status.RUNNING:
                    break
            break
        claimed += 1
        ok, job = execute_claimed_meeting_context_job(
            job,
            provider=provider,
            embedding_provider=embedding_provider,
        )
        jobs.append(job)
        if ok:
            succeeded += 1
        else:
            failed += 1

    return MeetingContextJobBatchResult(
        claimed=claimed,
        succeeded=succeeded,
        failed=failed,
        jobs=tuple(jobs),
    )
