"""Create and resolve project-scoped EntityEmbeddingRunJob rows."""

from __future__ import annotations

import logging
from uuid import UUID

from django.conf import settings
from django.db import IntegrityError, transaction

from apps.analysis.models import EntityEmbeddingRunJob
from src.embeddings.cohort import EmbeddingCohort, load_production_embedding_cohort
from src.embeddings.errors import EmbeddingConfigError

logger = logging.getLogger(__name__)


class EmbeddingEnqueueDisabled(EmbeddingConfigError):
    """Kill-switch blocked creating a new embedding job."""


def disabled_project_ids() -> set[str]:
    raw = getattr(settings, "ENTITY_EMBEDDING_DISABLED_PROJECT_IDS", None) or []
    if isinstance(raw, str):
        raw = [part.strip() for part in raw.split(",") if part.strip()]
    return {str(item).strip().lower() for item in raw if str(item).strip()}


def enqueue_block_reason(project, cohort: EmbeddingCohort) -> str | None:
    if not cohort.enqueue_enabled:
        return f"cohort {cohort.cohort_id} has enqueue_enabled=false"
    project_id = str(getattr(project, "pk", project)).lower()
    if project_id in disabled_project_ids():
        return f"project {project_id} is listed in ENTITY_EMBEDDING_DISABLED_PROJECT_IDS"
    return None


def get_active_entity_embedding_job_for_project(project) -> EntityEmbeddingRunJob | None:
    return (
        EntityEmbeddingRunJob.objects.filter(
            project=project,
            status__in=[
                EntityEmbeddingRunJob.Status.QUEUED,
                EntityEmbeddingRunJob.Status.RUNNING,
            ],
        )
        .order_by("created_at")
        .first()
    )


def get_latest_entity_embedding_job_for_project(project) -> EntityEmbeddingRunJob | None:
    return (
        EntityEmbeddingRunJob.objects.filter(project=project)
        .order_by("-created_at")
        .first()
    )


def _job_kwargs_from_cohort(cohort: EmbeddingCohort) -> dict:
    return {
        "embedding_model_id": cohort.model_id,
        "embedding_model_revision": cohort.model_revision,
        "embedding_dimensions": cohort.dimensions,
        "embedding_normalization_version": cohort.normalization_version,
        "embedding_input_prefix_policy": cohort.input_prefix_policy,
        "embedding_max_input_tokens": cohort.max_input_tokens,
        "embedding_truncation_policy": cohort.truncation_policy,
        "embedding_pipeline_version": cohort.pipeline_version,
    }


def create_queued_entity_embedding_job_for_project(
    project,
    *,
    requested_by=None,
    cohort: EmbeddingCohort | None = None,
    metadata: dict | None = None,
) -> tuple[EntityEmbeddingRunJob, bool]:
    """
    Create a queued embedding job for a project, or reuse an active one.

    Fail-closed if the cohort or project kill-switch is on. An already
    queued/running job is returned and is not cancelled.
    """
    existing = get_active_entity_embedding_job_for_project(project)
    if existing is not None:
        return existing, False

    cohort = cohort or load_production_embedding_cohort()
    blocked = enqueue_block_reason(project, cohort)
    if blocked:
        raise EmbeddingEnqueueDisabled(blocked)

    payload = {**(metadata or {})}
    payload["cohort_id"] = cohort.cohort_id
    payload["cohort"] = cohort.snapshot_dict()

    try:
        with transaction.atomic():
            job = EntityEmbeddingRunJob.objects.create(
                project=project,
                requested_by=requested_by,
                metadata=payload,
                **_job_kwargs_from_cohort(cohort),
            )
        return job, True
    except IntegrityError:
        existing = get_active_entity_embedding_job_for_project(project)
        if existing is not None:
            return existing, False
        raise


def enqueue_after_summary_apply(project_id: UUID) -> None:
    """Best-effort on_commit hook. Never raises into the summary apply path."""
    from apps.projects.models import Project

    try:
        project = Project.objects.get(pk=project_id)
        create_queued_entity_embedding_job_for_project(project, requested_by=None)
    except EmbeddingEnqueueDisabled as exc:
        logger.info("Skip embedding enqueue after summary apply: %s", exc)
    except Exception:  # noqa: BLE001 - summary write already committed
        logger.exception(
            "Failed to enqueue EntityEmbeddingRunJob for project %s", project_id
        )
