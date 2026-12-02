"""Claim and execute queued EntityEmbeddingRunJob rows."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from django.db import transaction

from apps.analysis.entity_embedding_jobs import (
    EmbeddingEnqueueDisabled,
    create_queued_entity_embedding_job_for_project,
    get_active_entity_embedding_job_for_project,
)
from apps.analysis.entity_embedding_pipeline import (
    EmbeddingBackendError,
    run_entity_embedding_pipeline,
)
from apps.analysis.entity_embedding_read import count_actionable_summaries
from apps.analysis.models import EntityEmbeddingRunJob
from src.embeddings.cohort import EmbeddingCohort, load_embedding_cohort, load_production_embedding_cohort
from src.embeddings.provider import EmbeddingProvider, SentenceTransformerEmbeddingProvider

logger = logging.getLogger(__name__)

MAX_DRAIN_PASSES = 8


@dataclass(frozen=True)
class EntityEmbeddingJobBatchResult:
    claimed: int
    succeeded: int
    failed: int
    jobs: tuple[EntityEmbeddingRunJob, ...] = ()


def cohort_from_job(job: EntityEmbeddingRunJob) -> EmbeddingCohort:
    meta = job.metadata if isinstance(job.metadata, dict) else {}
    snapshot = meta.get("cohort") if isinstance(meta.get("cohort"), dict) else {}
    cohort_id = str(meta.get("cohort_id") or snapshot.get("cohort_id") or "job")
    return EmbeddingCohort(
        cohort_id=cohort_id,
        model_id=job.embedding_model_id,
        model_revision=job.embedding_model_revision,
        dimensions=int(job.embedding_dimensions),
        normalization_version=job.embedding_normalization_version,
        input_prefix_policy=job.embedding_input_prefix_policy,
        max_input_tokens=int(job.embedding_max_input_tokens),
        truncation_policy=job.embedding_truncation_policy,
        pipeline_version=job.embedding_pipeline_version,
        batch_size=int(snapshot.get("batch_size") or 16),
        device_policy=str(snapshot.get("device_policy") or "cpu_float32_canonical"),
        enqueue_enabled=True,
    )


def live_cohort_for_enqueue(job: EntityEmbeddingRunJob) -> EmbeddingCohort:
    """Registry cohort for a new follow-up job (honors current kill-switch)."""
    meta = job.metadata if isinstance(job.metadata, dict) else {}
    cohort_id = str(meta.get("cohort_id") or "").strip()
    if cohort_id:
        return load_embedding_cohort(cohort_id)
    return load_production_embedding_cohort()


def build_embedding_provider(
    cohort: EmbeddingCohort,
    *,
    provider: EmbeddingProvider | None = None,
) -> EmbeddingProvider:
    if provider is not None:
        return provider
    return SentenceTransformerEmbeddingProvider(cohort)


def claim_next_queued_job(*, project=None) -> EntityEmbeddingRunJob | None:
    with transaction.atomic():
        qs = (
            EntityEmbeddingRunJob.objects.select_for_update()
            .filter(status=EntityEmbeddingRunJob.Status.QUEUED)
            .order_by("created_at", "id")
        )
        if project is not None:
            qs = qs.filter(project_id=project.pk)
        job = qs.first()
        if job is None:
            return None
        job.mark_running()
    return EntityEmbeddingRunJob.objects.select_related("project").get(pk=job.pk)


def claim_queued_job(job: EntityEmbeddingRunJob) -> EntityEmbeddingRunJob | None:
    with transaction.atomic():
        locked = (
            EntityEmbeddingRunJob.objects.select_for_update()
            .filter(pk=job.pk, status=EntityEmbeddingRunJob.Status.QUEUED)
            .first()
        )
        if locked is None:
            return None
        locked.mark_running()
    return EntityEmbeddingRunJob.objects.select_related("project").get(pk=locked.pk)


def _progress_callback(job: EntityEmbeddingRunJob):
    def _on_progress(result) -> None:
        job.selected = int(result.selected or 0)
        job.embedded = int(result.embedded or 0)
        job.skipped_current = int(result.skipped_current or 0)
        job.failed = int(result.failed or 0)
        job.batches_total = int(result.batches_total or 0)
        job.batches_processed = int(result.batches_processed or 0)
        job.batches_retried = int(result.batches_retried or 0)
        job.save(
            update_fields=[
                "selected",
                "embedded",
                "skipped_current",
                "failed",
                "batches_total",
                "batches_processed",
                "batches_retried",
                "updated_at",
            ]
        )

    return _on_progress


def fail_entity_embedding_job(
    job: EntityEmbeddingRunJob,
    exc_or_message,
    *,
    metadata: dict | None = None,
    **counters,
) -> EntityEmbeddingRunJob:
    fail_meta = {
        "entity_embedding_run_job_id": str(job.id),
        "stage": "job_runner",
        **(metadata or {}),
    }
    job.mark_failed(exc_or_message, metadata=fail_meta, **counters)
    job.refresh_from_db()
    return job


def execute_claimed_entity_embedding_job(
    job: EntityEmbeddingRunJob,
    *,
    provider: EmbeddingProvider | None = None,
) -> tuple[bool, EntityEmbeddingRunJob]:
    """
    Execute a job already marked running.

    Model inference stays outside the claim lock. Before terminal success the
    runner re-checks missing/stale rows so a concurrent summary apply is
    drained here or queued as a follow-up job after completion.
    """
    cohort = cohort_from_job(job)
    try:
        encoder = build_embedding_provider(cohort, provider=provider)
    except Exception as exc:  # noqa: BLE001 - surface load errors as job failure
        return False, fail_entity_embedding_job(job, exc)

    totals = {
        "selected": 0,
        "embedded": 0,
        "skipped_current": 0,
        "failed": 0,
        "batches_total": 0,
        "batches_processed": 0,
        "batches_retried": 0,
    }
    failed_rows: list[dict] = []
    last_result = None
    try:
        for _pass in range(MAX_DRAIN_PASSES):
            last_result = run_entity_embedding_pipeline(
                job.project,
                cohort=cohort,
                provider=encoder,
                on_progress=_progress_callback(job),
            )
            for key in totals:
                totals[key] += int(getattr(last_result, key) or 0)
            failed_rows.extend(last_result.failed_rows)
            remaining = count_actionable_summaries(
                job.project, cohort, provider=encoder
            )
            if remaining == 0 or last_result.failed:
                break
    except EmbeddingBackendError as exc:
        return False, fail_entity_embedding_job(job, exc, **totals)
    except Exception as exc:  # noqa: BLE001 - convert to terminal job failure
        return False, fail_entity_embedding_job(job, exc, **totals)

    meta = {
        "entity_embedding_run_job_id": str(job.id),
        "cohort_id": cohort.cohort_id,
        "partial_failure": bool(totals["failed"]),
        "failed_rows": failed_rows[:200],
        "truncated_inputs": last_result.truncated if last_result else 0,
        "drain_selected": totals["selected"],
    }
    if totals["failed"]:
        return False, fail_entity_embedding_job(
            job,
            "Entity embedding pipeline had permanent row failures",
            metadata=meta,
            **totals,
        )

    remaining = count_actionable_summaries(job.project, cohort, provider=encoder)
    job.mark_succeeded(metadata=meta, **totals)
    job.refresh_from_db()
    if remaining:
        try:
            create_queued_entity_embedding_job_for_project(
                job.project,
                requested_by=job.requested_by,
                cohort=live_cohort_for_enqueue(job),
                metadata={"reason": "concurrent_summary_apply"},
            )
        except EmbeddingEnqueueDisabled as exc:
            logger.info(
                "Skip follow-up embedding job for project %s: %s",
                job.project_id,
                exc,
            )
        except Exception:  # noqa: BLE001 - follow-up enqueue must not flip success
            logger.exception(
                "Could not enqueue follow-up embedding job for project %s",
                job.project_id,
            )
    return True, job


def process_queued_entity_embedding_jobs(
    *,
    limit: int = 1,
    project=None,
    provider: EmbeddingProvider | None = None,
) -> EntityEmbeddingJobBatchResult:
    if limit < 1:
        raise ValueError("limit must be >= 1")

    claimed = 0
    succeeded = 0
    failed = 0
    jobs: list[EntityEmbeddingRunJob] = []

    for _ in range(limit):
        job = claim_next_queued_job(project=project)
        if job is None:
            if project is not None:
                active = get_active_entity_embedding_job_for_project(project)
                if active is not None and active.status == active.Status.RUNNING:
                    break
            break
        claimed += 1
        ok, job = execute_claimed_entity_embedding_job(job, provider=provider)
        jobs.append(job)
        if ok:
            succeeded += 1
        else:
            failed += 1

    return EntityEmbeddingJobBatchResult(
        claimed=claimed,
        succeeded=succeeded,
        failed=failed,
        jobs=tuple(jobs),
    )
