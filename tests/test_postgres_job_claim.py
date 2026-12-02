"""PostgreSQL-oriented checks for job claim locking and partial unique constraints.

Existing model tests already cover sequential uniqueness. This module adds a
concurrent ``select_for_update`` claim rehearsal that is skipped on SQLite,
where row-level locks are not real.
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import pytest
from django.db import IntegrityError, connection, connections, transaction

from apps.analysis.entity_embedding_job_runner import (
    claim_next_queued_job as claim_entity_embedding_job,
)
from apps.analysis.entity_embedding_jobs import create_queued_entity_embedding_job_for_project
from apps.analysis.entity_summary_job_runner import (
    claim_next_queued_job as claim_entity_summary_job,
)
from apps.analysis.models import EntityEmbeddingRunJob, EntitySummaryRunJob, NerRunJob
from apps.analysis.ner_job_runner import claim_next_queued_job as claim_ner_job
from apps.core.db_job_worker import (
    PostgresAdvisoryLock,
    claim_selected_job,
    select_global_fifo_job,
)
from apps.meetings.asr_job_runner import claim_next_queued_job as claim_asr_job
from apps.meetings.models import AsrRunJob, Meeting
from apps.projects.models import Project

pytestmark = pytest.mark.django_db(transaction=True)


def _meeting(title: str) -> Meeting:
    project = Project.objects.create(name=f"Project {title}")
    return Meeting.objects.create(project=project, title=title)


def _require_postgres() -> None:
    if connection.vendor != "postgresql":
        pytest.skip("select_for_update concurrency requires PostgreSQL")


def _claim_in_threads(claim_fn: Callable):
    barrier = threading.Barrier(2, timeout=10)
    results: list = [None, None]
    errors: list[BaseException] = []

    def worker(index: int) -> None:
        try:
            barrier.wait()
            job = claim_fn()
            results[index] = job.pk if job is not None else None
        except BaseException as exc:  # noqa: BLE001 — surface any thread failure
            errors.append(exc)
        finally:
            connections.close_all()

    threads = [
        threading.Thread(target=worker, args=(0,)),
        threading.Thread(target=worker, args=(1,)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)
        assert not thread.is_alive(), "claim thread did not finish"

    if errors:
        raise errors[0]
    return results


@pytest.mark.parametrize(
    ("job_model", "claim_fn"),
    [
        (AsrRunJob, claim_asr_job),
        (NerRunJob, claim_ner_job),
        (EntitySummaryRunJob, claim_entity_summary_job),
    ],
)
def test_partial_unique_rejects_second_active_job(job_model, claim_fn) -> None:
    meeting = _meeting(f"uniq-{job_model.__name__}")
    job_model.objects.create(meeting=meeting, status=job_model.Status.QUEUED)
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            job_model.objects.create(meeting=meeting, status=job_model.Status.QUEUED)
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            job_model.objects.create(meeting=meeting, status=job_model.Status.RUNNING)


@pytest.mark.parametrize(
    ("job_model", "claim_fn"),
    [
        (AsrRunJob, claim_asr_job),
        (NerRunJob, claim_ner_job),
        (EntitySummaryRunJob, claim_entity_summary_job),
    ],
)
def test_concurrent_claim_gives_job_to_one_worker(job_model, claim_fn) -> None:
    _require_postgres()
    meeting = _meeting(f"claim-{job_model.__name__}")
    job = job_model.objects.create(meeting=meeting, status=job_model.Status.QUEUED)

    claimed = _claim_in_threads(claim_fn)
    winners = [pk for pk in claimed if pk is not None]
    assert len(winners) == 1
    assert winners[0] == job.pk

    job.refresh_from_db()
    assert job.status == job_model.Status.RUNNING
    assert job_model.objects.filter(status=job_model.Status.QUEUED).count() == 0


def test_concurrent_global_fifo_claim_does_not_double_execute() -> None:
    _require_postgres()
    meeting = _meeting("global-fifo")
    job = AsrRunJob.objects.create(meeting=meeting, status=AsrRunJob.Status.QUEUED)

    def _claim_global():
        selected = select_global_fifo_job()
        if selected is None:
            return None
        return claim_selected_job(selected)

    claimed = _claim_in_threads(_claim_global)
    winners = [pk for pk in claimed if pk is not None]
    assert len(winners) == 1
    assert winners[0] == job.pk
    job.refresh_from_db()
    assert job.status == AsrRunJob.Status.RUNNING


def test_advisory_lock_is_exclusive() -> None:
    _require_postgres()
    first = PostgresAdvisoryLock(9_120_013)
    second = PostgresAdvisoryLock(9_120_013)
    assert first.acquire() is True
    try:
        assert second.acquire() is False
    finally:
        first.release()
    third = PostgresAdvisoryLock(9_120_013)
    assert third.acquire() is True
    third.release()


def test_embedding_partial_unique_and_concurrent_claim() -> None:
    _require_postgres()
    project = Project.objects.create(name="embed-claim")
    job, _ = create_queued_entity_embedding_job_for_project(project)
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            EntityEmbeddingRunJob.objects.create(
                project=project,
                status=EntityEmbeddingRunJob.Status.QUEUED,
                embedding_model_id=job.embedding_model_id,
                embedding_model_revision=job.embedding_model_revision,
                embedding_dimensions=job.embedding_dimensions,
                embedding_normalization_version=job.embedding_normalization_version,
                embedding_input_prefix_policy=job.embedding_input_prefix_policy,
                embedding_max_input_tokens=job.embedding_max_input_tokens,
                embedding_truncation_policy=job.embedding_truncation_policy,
                embedding_pipeline_version=job.embedding_pipeline_version,
            )
    claimed = _claim_in_threads(claim_entity_embedding_job)
    winners = [pk for pk in claimed if pk is not None]
    assert len(winners) == 1
    assert winners[0] == job.pk
    job.refresh_from_db()
    assert job.status == EntityEmbeddingRunJob.Status.RUNNING
