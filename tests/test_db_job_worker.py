"""Tests for the unified DB-job worker (ADR-012)."""

from __future__ import annotations

from datetime import timedelta
from io import StringIO

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import connection
from django.utils import timezone

from apps.analysis.meeting_context_jobs import create_queued_meeting_context_job_for_meeting
from apps.analysis.entity_summary_jobs import create_queued_entity_summary_job_for_meeting
from apps.analysis.models import (
    EntityEmbeddingRunJob,
    EntitySummaryRunJob,
    MeetingAnalysisState,
    MeetingSummaryRunJob,
    NerRunJob,
)
from apps.analysis.ner_jobs import create_queued_ner_job_for_meeting
from apps.core.db_job_worker import (
    JOB_ASR,
    JOB_ENTITY_EMBEDDING,
    JOB_ENTITY_SUMMARY,
    JOB_MEETING_CONTEXT,
    JOB_NER,
    STALE_WORKER_JOB,
    PostgresAdvisoryLock,
    WorkerLockError,
    WorkerRuntime,
    WorkerSettings,
    recover_stale_jobs,
    run_worker_loop,
    select_global_fifo_job,
)
from apps.meetings.asr_jobs import create_queued_asr_job_for_meeting
from apps.meetings.models import AsrRunJob, Meeting
from apps.projects.models import Project
from tests.test_permission_matrix import build_permission_matrix_fixture


def _settings(**overrides) -> WorkerSettings:
    values = {
        "idle_interval_sec": 0.01,
        "max_idle_interval_sec": 0.05,
        "idle_backoff_multiplier": 2.0,
        "stale_asr_timeout_sec": 7200,
        "stale_ner_timeout_sec": 3600,
        "stale_entity_summary_timeout_sec": 3600,
        "stale_entity_embedding_timeout_sec": 3600,
        "stale_meeting_context_timeout_sec": 3600,
        "advisory_lock_key": 8120012,
    }
    values.update(overrides)
    return WorkerSettings(**values)


def _meeting(title: str) -> Meeting:
    project = Project.objects.create(name=f"Project {title}")
    return Meeting.objects.create(project=project, title=title)


def _succeed_asr(job):
    job.mark_succeeded(metadata={"asr_model": "mock"})
    job.refresh_from_db()
    return True, job


def _succeed_ner(job):
    job.mark_succeeded()
    job.refresh_from_db()
    return True, job


def _succeed_entity_summary(job):
    job.mark_succeeded(summaries_created=1)
    job.refresh_from_db()
    return True, job


def _succeed_entity_embedding(job):
    job.mark_succeeded(embedded=1)
    job.refresh_from_db()
    return True, job


def _succeed_meeting_context(job):
    job.mark_succeeded(metadata={"stage": "embed"})
    job.refresh_from_db()
    return True, job


@pytest.fixture
def stub_executors(monkeypatch):
    monkeypatch.setattr(
        "apps.core.db_job_worker.execute_claimed_asr_job", _succeed_asr
    )
    monkeypatch.setattr(
        "apps.core.db_job_worker.execute_claimed_ner_job", _succeed_ner
    )
    monkeypatch.setattr(
        "apps.core.db_job_worker.execute_claimed_entity_summary_job",
        _succeed_entity_summary,
    )
    monkeypatch.setattr(
        "apps.core.db_job_worker.execute_claimed_entity_embedding_job",
        _succeed_entity_embedding,
    )
    monkeypatch.setattr(
        "apps.core.db_job_worker.execute_claimed_meeting_context_job",
        _succeed_meeting_context,
    )


@pytest.mark.django_db
def test_global_fifo_picks_oldest_across_types(stub_executors) -> None:
    now = timezone.now()
    asr_meeting = _meeting("ASR later")
    ner_meeting = _meeting("NER oldest")
    es_meeting = _meeting("ES middle")
    user = build_permission_matrix_fixture().users["pm"]

    asr_job, _ = create_queued_asr_job_for_meeting(asr_meeting)
    ner_job, _ = create_queued_ner_job_for_meeting(ner_meeting, requested_by=user)
    es_job, _ = create_queued_entity_summary_job_for_meeting(
        es_meeting, requested_by=user
    )
    AsrRunJob.objects.filter(pk=asr_job.pk).update(created_at=now + timedelta(seconds=3))
    NerRunJob.objects.filter(pk=ner_job.pk).update(created_at=now)
    EntitySummaryRunJob.objects.filter(pk=es_job.pk).update(
        created_at=now + timedelta(seconds=1)
    )

    selected = select_global_fifo_job()
    assert selected is not None
    assert selected.key == JOB_NER
    assert selected.job.pk == ner_job.pk

    result = run_worker_loop(
        once=True,
        worker_settings=_settings(),
        acquire_lock=False,
    )
    assert result.claimed == 1
    ner_job.refresh_from_db()
    asr_job.refresh_from_db()
    es_job.refresh_from_db()
    assert ner_job.status == NerRunJob.Status.SUCCEEDED
    assert asr_job.status == AsrRunJob.Status.QUEUED
    assert es_job.status == EntitySummaryRunJob.Status.QUEUED

    selected = select_global_fifo_job()
    assert selected is not None
    assert selected.key == JOB_ENTITY_SUMMARY


@pytest.mark.django_db
def test_fifo_includes_meeting_context_jobs(stub_executors) -> None:
    now = timezone.now()
    ctx_meeting = _meeting("CTX oldest")
    asr_meeting = _meeting("ASR later ctx")
    ctx_job, _ = create_queued_meeting_context_job_for_meeting(ctx_meeting)
    asr_job, _ = create_queued_asr_job_for_meeting(asr_meeting)
    MeetingSummaryRunJob.objects.filter(pk=ctx_job.pk).update(created_at=now)
    AsrRunJob.objects.filter(pk=asr_job.pk).update(created_at=now + timedelta(seconds=2))
    selected = select_global_fifo_job()
    assert selected is not None
    assert selected.key == JOB_MEETING_CONTEXT
    assert selected.job.pk == ctx_job.pk


@pytest.mark.django_db
def test_one_at_a_time_and_once_flag(monkeypatch) -> None:
    user = build_permission_matrix_fixture().users["pm"]
    first = _meeting("First")
    second = _meeting("Second")
    create_queued_ner_job_for_meeting(first, requested_by=user)
    create_queued_ner_job_for_meeting(second, requested_by=user)

    in_flight: list = []
    seen: list = []

    def _execute(job):
        assert not in_flight
        in_flight.append(job.pk)
        seen.append(job.meeting_id)
        job.mark_succeeded()
        job.refresh_from_db()
        in_flight.pop()
        return True, job

    monkeypatch.setattr("apps.core.db_job_worker.execute_claimed_ner_job", _execute)
    result = run_worker_loop(
        once=True,
        worker_settings=_settings(),
        acquire_lock=False,
    )

    assert result.claimed == 1
    assert len(seen) == 1
    assert NerRunJob.objects.filter(status=NerRunJob.Status.QUEUED).count() == 1


@pytest.mark.django_db
def test_bounded_backoff_on_empty_queue() -> None:
    waits: list[float] = []
    runtime = WorkerRuntime()

    def fake_wait(seconds: float) -> bool:
        waits.append(seconds)
        if len(waits) >= 5:
            runtime.stop_event.set()
            return True
        return False

    runtime.wait = fake_wait
    result = run_worker_loop(
        worker_settings=_settings(
            idle_interval_sec=2,
            max_idle_interval_sec=30,
            idle_backoff_multiplier=2,
        ),
        runtime=runtime,
        acquire_lock=False,
    )
    assert waits == [2, 4, 8, 16, 30]
    assert result.claimed == 0


@pytest.mark.django_db
def test_graceful_stop_before_next_claim(stub_executors, monkeypatch) -> None:
    user = build_permission_matrix_fixture().users["pm"]
    first = _meeting("Stop first")
    second = _meeting("Stop second")
    create_queued_ner_job_for_meeting(first, requested_by=user)
    create_queued_ner_job_for_meeting(second, requested_by=user)
    runtime = WorkerRuntime()

    def _execute(job):
        runtime.stop_event.set()
        job.mark_succeeded()
        job.refresh_from_db()
        return True, job

    monkeypatch.setattr("apps.core.db_job_worker.execute_claimed_ner_job", _execute)
    result = run_worker_loop(
        worker_settings=_settings(),
        runtime=runtime,
        acquire_lock=False,
    )
    assert result.claimed == 1
    assert NerRunJob.objects.filter(status=NerRunJob.Status.QUEUED).count() == 1


@pytest.mark.django_db
def test_executor_failure_is_isolated(monkeypatch) -> None:
    user = build_permission_matrix_fixture().users["pm"]
    boom_meeting = _meeting("Boom")
    ok_meeting = _meeting("Ok")
    create_queued_ner_job_for_meeting(boom_meeting, requested_by=user)
    create_queued_ner_job_for_meeting(ok_meeting, requested_by=user)

    calls = {"n": 0}

    def _execute(job):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("executor exploded")
        job.mark_succeeded()
        job.refresh_from_db()
        return True, job

    monkeypatch.setattr("apps.core.db_job_worker.execute_claimed_ner_job", _execute)
    monkeypatch.setattr("apps.core.db_job_worker.execute_claimed_asr_job", _succeed_asr)
    monkeypatch.setattr(
        "apps.core.db_job_worker.execute_claimed_entity_summary_job",
        _succeed_entity_summary,
    )
    monkeypatch.setattr(
        "apps.core.db_job_worker.execute_claimed_entity_embedding_job",
        _succeed_entity_embedding,
    )
    monkeypatch.setattr(
        "apps.core.db_job_worker.execute_claimed_meeting_context_job",
        _succeed_meeting_context,
    )
    runtime = WorkerRuntime()

    def fake_wait(_seconds: float) -> bool:
        runtime.stop_event.set()
        return True

    runtime.wait = fake_wait
    result = run_worker_loop(
        worker_settings=_settings(),
        runtime=runtime,
        acquire_lock=False,
    )
    assert result.claimed == 2
    assert result.failed == 1
    assert result.succeeded == 1
    assert NerRunJob.objects.filter(status=NerRunJob.Status.FAILED).count() == 1
    assert NerRunJob.objects.filter(status=NerRunJob.Status.SUCCEEDED).count() == 1


@pytest.mark.django_db
def test_stale_recovery_fail_only_and_idempotent() -> None:
    now = timezone.now()
    asr_meeting = _meeting("stale-asr")
    ner_meeting = _meeting("stale-ner")
    fresh_meeting = _meeting("fresh-asr")
    user = build_permission_matrix_fixture().users["pm"]

    stale_asr = AsrRunJob.objects.create(
        meeting=asr_meeting,
        status=AsrRunJob.Status.RUNNING,
        started_at=now - timedelta(hours=3),
    )
    stale_ner = NerRunJob.objects.create(
        meeting=ner_meeting,
        requested_by=user,
        status=NerRunJob.Status.RUNNING,
        started_at=now - timedelta(hours=2),
    )
    MeetingAnalysisState.objects.create(
        meeting=ner_meeting,
        ner_status=MeetingAnalysisState.NerStatus.RUNNING,
    )
    fresh_asr = AsrRunJob.objects.create(
        meeting=fresh_meeting,
        status=AsrRunJob.Status.RUNNING,
        started_at=now,
    )

    stale_es = EntitySummaryRunJob.objects.create(
        meeting=_meeting("stale-es"),
        requested_by=user,
        status=EntitySummaryRunJob.Status.RUNNING,
        started_at=now - timedelta(hours=2),
    )
    stale_embed = EntityEmbeddingRunJob.objects.create(
        project=stale_es.meeting.project,
        requested_by=user,
        status=EntityEmbeddingRunJob.Status.RUNNING,
        started_at=now - timedelta(hours=2),
        embedding_model_id="m",
        embedding_model_revision="3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
        embedding_dimensions=1024,
        embedding_normalization_version="l2-v1",
        embedding_input_prefix_policy="query_colon",
        embedding_max_input_tokens=512,
        embedding_truncation_policy="tokenizer_head_v1",
        embedding_pipeline_version="entity-embedding-v1",
    )
    stale_ctx = MeetingSummaryRunJob.objects.create(
        meeting=_meeting("stale-ctx"),
        requested_by=user,
        status=MeetingSummaryRunJob.Status.RUNNING,
        started_at=now - timedelta(hours=2),
    )
    recovered = recover_stale_jobs(now=now, worker_settings=_settings())
    assert {job.pk for job in recovered} == {
        stale_asr.pk,
        stale_ner.pk,
        stale_es.pk,
        stale_embed.pk,
        stale_ctx.pk,
    }

    stale_asr.refresh_from_db()
    stale_ner.refresh_from_db()
    fresh_asr.refresh_from_db()
    assert stale_asr.status == AsrRunJob.Status.FAILED
    assert stale_asr.error_code == STALE_WORKER_JOB
    assert stale_asr.metadata.get("job_type") == JOB_ASR
    assert stale_ner.status == NerRunJob.Status.FAILED
    assert stale_ner.error_code == STALE_WORKER_JOB
    state = MeetingAnalysisState.objects.get(meeting=ner_meeting)
    assert state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert state.error_code == STALE_WORKER_JOB
    stale_es.refresh_from_db()
    stale_embed.refresh_from_db()
    assert stale_es.status == EntitySummaryRunJob.Status.FAILED
    assert stale_es.error_code == STALE_WORKER_JOB
    assert stale_embed.status == EntityEmbeddingRunJob.Status.FAILED
    assert stale_embed.error_code == STALE_WORKER_JOB
    assert stale_embed.metadata.get("job_type") == JOB_ENTITY_EMBEDDING
    stale_ctx.refresh_from_db()
    assert stale_ctx.status == MeetingSummaryRunJob.Status.FAILED
    assert stale_ctx.error_code == STALE_WORKER_JOB
    assert stale_ctx.metadata.get("job_type") == JOB_MEETING_CONTEXT
    assert fresh_asr.status == AsrRunJob.Status.RUNNING

    again = recover_stale_jobs(now=now, worker_settings=_settings())
    assert again == []

    new_job, created = create_queued_ner_job_for_meeting(
        ner_meeting, requested_by=user
    )
    assert created is True
    assert new_job.status == NerRunJob.Status.QUEUED
    assert new_job.pk != stale_ner.pk


@pytest.mark.django_db
def test_command_once_and_recover_stale_only(stub_executors) -> None:
    meeting = _meeting("cli-once")
    create_queued_asr_job_for_meeting(meeting)
    out = StringIO()
    call_command("run_db_job_worker", once=True, stdout=out, stderr=StringIO())
    assert AsrRunJob.objects.get(meeting=meeting).status == AsrRunJob.Status.SUCCEEDED
    assert "claimed=1" in out.getvalue()

    empty = StringIO()
    call_command("run_db_job_worker", recover_stale_only=True, stdout=empty, stderr=StringIO())
    assert "Recovered 0" in empty.getvalue()


@pytest.mark.django_db
def test_daemon_requires_postgres() -> None:
    if connection.vendor == "postgresql":
        pytest.skip("daemon is allowed on PostgreSQL")
    with pytest.raises(CommandError, match="PostgreSQL"):
        call_command("run_db_job_worker", stdout=StringIO(), stderr=StringIO())


@pytest.mark.django_db(transaction=True)
def test_advisory_lock_rejects_second_holder() -> None:
    if connection.vendor != "postgresql":
        pytest.skip("advisory lock requires PostgreSQL")
    first = PostgresAdvisoryLock(9_120_012)
    second = PostgresAdvisoryLock(9_120_012)
    assert first.acquire() is True
    try:
        assert second.acquire() is False
        with pytest.raises(WorkerLockError):
            run_worker_loop(
                once=True,
                worker_settings=_settings(advisory_lock_key=9_120_012),
                lock=second,
                acquire_lock=True,
            )
    finally:
        first.release()
