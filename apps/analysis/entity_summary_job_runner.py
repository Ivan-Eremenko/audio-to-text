"""Claim and execute queued EntitySummaryRunJob rows (shared by CLI and web)."""

from __future__ import annotations

from dataclasses import dataclass

from django.db import transaction

from apps.analysis.entity_summary_export import normalize_entity_summary_categories
from apps.analysis.entity_summary_jobs import get_active_entity_summary_job_for_meeting
from apps.analysis.entity_summary_pipeline import run_meeting_entity_summaries
from apps.analysis.models import EntitySummaryRunJob


@dataclass(frozen=True)
class EntitySummaryJobBatchResult:
    claimed: int
    succeeded: int
    failed: int
    jobs: tuple[EntitySummaryRunJob, ...] = ()


def claim_next_queued_job(*, meeting=None) -> EntitySummaryRunJob | None:
    """
    Atomically claim the oldest queued EntitySummaryRunJob.

    When ``meeting`` is set, only that meeting's queue is considered.
    Execution happens outside this transaction so LLM work does not hold locks.
    """
    with transaction.atomic():
        qs = (
            EntitySummaryRunJob.objects.select_for_update()
            .filter(status=EntitySummaryRunJob.Status.QUEUED)
            .order_by("created_at", "id")
        )
        if meeting is not None:
            qs = qs.filter(meeting_id=meeting.pk)
        job = qs.first()
        if job is None:
            return None
        if job.status != EntitySummaryRunJob.Status.QUEUED:
            return None
        job.mark_running()
    return EntitySummaryRunJob.objects.select_related("meeting").get(pk=job.pk)


def claim_queued_job(job: EntitySummaryRunJob) -> EntitySummaryRunJob | None:
    """Atomically claim this queued job if it is still queued."""
    with transaction.atomic():
        locked = (
            EntitySummaryRunJob.objects.select_for_update()
            .filter(pk=job.pk, status=EntitySummaryRunJob.Status.QUEUED)
            .first()
        )
        if locked is None:
            return None
        locked.mark_running()
    return EntitySummaryRunJob.objects.select_related("meeting").get(pk=locked.pk)


def _requested_model_id(job: EntitySummaryRunJob) -> str | None:
    meta = job.metadata if isinstance(job.metadata, dict) else {}
    value = meta.get("requested_model_id")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _job_categories(job: EntitySummaryRunJob) -> tuple[str, ...]:
    meta = job.metadata if isinstance(job.metadata, dict) else {}
    raw = meta.get("categories")
    if raw is None:
        return normalize_entity_summary_categories(None)
    if not isinstance(raw, (list, tuple)):
        return normalize_entity_summary_categories(None)
    return normalize_entity_summary_categories(raw)


def _progress_callback(job: EntitySummaryRunJob):
    def _on_progress(
        *,
        chunks_processed: int,
        chunks_total: int,
        triples_total: int,
    ) -> None:
        job.chunks_processed = int(chunks_processed or 0)
        job.chunks_total = int(chunks_total or 0)
        job.triples_total = int(triples_total or 0)
        job.save(
            update_fields=[
                "chunks_processed",
                "chunks_total",
                "triples_total",
                "updated_at",
            ]
        )

    return _on_progress


def fail_entity_summary_job(
    job: EntitySummaryRunJob,
    exc_or_message,
    *,
    metadata: dict | None = None,
) -> EntitySummaryRunJob:
    """Mark job failed; return the refreshed job."""
    fail_meta = {
        "entity_summary_run_job_id": str(job.id),
        "stage": "job_runner",
        **(metadata or {}),
    }
    requested = _requested_model_id(job)
    if requested:
        fail_meta["requested_model_id"] = requested
    job.mark_failed(exc_or_message, metadata=fail_meta)
    job.refresh_from_db()
    return job


def execute_claimed_entity_summary_job(
    job: EntitySummaryRunJob,
) -> tuple[bool, EntitySummaryRunJob]:
    """
    Execute a job that is already marked running.

    Returns ``(succeeded, job)`` with a refreshed job row.
    """
    meeting = job.meeting
    requested_model_id = _requested_model_id(job)
    categories = _job_categories(job)

    try:
        result = run_meeting_entity_summaries(
            meeting,
            apply=True,
            include_unreviewed=False,
            categories=categories,
            model=requested_model_id,
            on_progress=_progress_callback(job),
        )
    except Exception as exc:  # noqa: BLE001 - convert to terminal job failure
        return False, fail_entity_summary_job(job, exc)

    meta = {
        "entity_summary_run_job_id": str(job.id),
        "triple_count": result.triple_count,
        "chunk_count": result.chunk_count,
        "model_id": result.model_id,
        "dry_run": result.dry_run,
        "triples_total": result.triple_count,
        "chunks_total": result.chunk_count,
        "chunks_processed": result.chunk_count if result.ok else job.chunks_processed,
        "categories": list(categories),
    }
    if result.duration_sec is not None:
        meta["duration_sec"] = result.duration_sec
    if result.duration_label:
        meta["duration_label"] = result.duration_label
    if requested_model_id:
        meta["requested_model_id"] = requested_model_id

    if not result.ok:
        error = result.error or "EntitySummary pipeline failed"
        if result.issues:
            error = f"{error}; " + "; ".join(result.issues[:5])
        return False, fail_entity_summary_job(job, error, metadata=meta)

    job.mark_succeeded(summaries_created=result.created, metadata=meta)
    job.refresh_from_db()
    return True, job


def process_queued_entity_summary_jobs(
    *,
    limit: int = 1,
    meeting=None,
) -> EntitySummaryJobBatchResult:
    """Claim and execute up to ``limit`` queued jobs."""
    if limit < 1:
        raise ValueError("limit must be >= 1")

    claimed = 0
    succeeded = 0
    failed = 0
    jobs: list[EntitySummaryRunJob] = []

    for _ in range(limit):
        job = claim_next_queued_job(meeting=meeting)
        if job is None:
            # No queued job; still surface a running job if present for callers.
            if meeting is not None:
                active = get_active_entity_summary_job_for_meeting(meeting)
                if active is not None and active.status == active.Status.RUNNING:
                    break
            break
        claimed += 1
        ok, job = execute_claimed_entity_summary_job(job)
        jobs.append(job)
        if ok:
            succeeded += 1
        else:
            failed += 1

    return EntitySummaryJobBatchResult(
        claimed=claimed,
        succeeded=succeeded,
        failed=failed,
        jobs=tuple(jobs),
    )
