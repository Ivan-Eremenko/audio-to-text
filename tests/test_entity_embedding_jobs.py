"""EntitySummary embedding jobs, kill-switch, and worker adapter tests."""

from __future__ import annotations

from datetime import timedelta
from io import StringIO
from unittest.mock import patch
from uuid import uuid4

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.db import IntegrityError, connection, transaction
from django.utils import timezone

from apps.analysis.entity_embedding_job_runner import (
    execute_claimed_entity_embedding_job,
    process_queued_entity_embedding_jobs,
)
from apps.analysis.entity_embedding_jobs import (
    EmbeddingEnqueueDisabled,
    create_queued_entity_embedding_job_for_project,
    get_active_entity_embedding_job_for_project,
)
from apps.analysis.entity_embedding_pipeline import (
    EntityEmbeddingPipelineResult,
    EmbeddingBackendError,
    run_entity_embedding_pipeline,
)
from apps.analysis.entity_summary_apply import apply_entity_summaries
from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityEmbeddingRunJob,
    EntitySummary,
)
from apps.core.db_job_worker import (
    JOB_ENTITY_EMBEDDING,
    STALE_WORKER_JOB,
    recover_stale_jobs,
    select_global_fifo_job,
)
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project
from src.contracts.entity_summary import EntitySummaryOutputItem
from src.embeddings.cohort import load_production_embedding_cohort
from src.embeddings.fake import FakeEmbeddingProvider
from tests.test_db_job_worker import _settings


def _project(name: str = "Embed") -> Project:
    return Project.objects.create(name=name)


def _summary_for(project, text: str = "We will complete the cloud migration in September.") -> EntitySummary:
    meeting = Meeting.objects.create(
        project=project, title=f"M {uuid4().hex[:8]}", sample_id=uuid4().hex
    )
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="S1")
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name=f"E {uuid4().hex[:6]}",
        category=EntityCategory.SYSTEM,
    )
    return EntitySummary.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        entity=entity,
        summary_text=text,
        relation_type="current_state",
        source_refs=[{"mention_id": str(uuid4()), "start_s": 1.0}],
    )


@pytest.mark.django_db
def test_create_queued_reuses_active() -> None:
    project = _project("reuse-emb")
    first, created = create_queued_entity_embedding_job_for_project(project)
    assert created is True
    second, created_again = create_queued_entity_embedding_job_for_project(project)
    assert created_again is False
    assert second.id == first.id
    assert EntityEmbeddingRunJob.objects.filter(project=project).count() == 1


@pytest.mark.django_db
def test_one_active_job_per_project_constraint() -> None:
    project = _project("uniq-emb")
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


@pytest.mark.django_db
def test_kill_switch_blocks_new_jobs(settings) -> None:
    project = _project("kill")
    settings.ENTITY_EMBEDDING_DISABLED_PROJECT_IDS = [str(project.id)]
    with pytest.raises(EmbeddingEnqueueDisabled, match="ENTITY_EMBEDDING_DISABLED"):
        create_queued_entity_embedding_job_for_project(project)
    assert EntityEmbeddingRunJob.objects.filter(project=project).count() == 0


@pytest.mark.django_db
def test_kill_switch_does_not_cancel_active_job(settings) -> None:
    project = _project("kill-active")
    job, _ = create_queued_entity_embedding_job_for_project(project)
    settings.ENTITY_EMBEDDING_DISABLED_PROJECT_IDS = [str(project.id)]
    reused, created = create_queued_entity_embedding_job_for_project(project)
    assert created is False
    assert reused.id == job.id
    assert reused.status == EntityEmbeddingRunJob.Status.QUEUED


@pytest.mark.django_db
def test_disabled_cohort_blocks_enqueue() -> None:
    project = _project("cohort-off")
    cohort = load_production_embedding_cohort()
    from dataclasses import replace

    disabled = replace(cohort, enqueue_enabled=False)
    with pytest.raises(EmbeddingEnqueueDisabled, match="enqueue_enabled=false"):
        create_queued_entity_embedding_job_for_project(project, cohort=disabled)


@pytest.mark.django_db
def test_runner_hash_skip_and_partial_failure() -> None:
    project = _project("runner")
    _summary_for(project)
    job, _ = create_queued_entity_embedding_job_for_project(project)
    first = EntityEmbeddingPipelineResult(selected=1, embedded=1, skipped_current=0)
    second = EntityEmbeddingPipelineResult(selected=1, skipped_current=1)

    calls = {"n": 0}

    def _run(*args, **kwargs):
        calls["n"] += 1
        return first if calls["n"] == 1 else second

    with patch(
        "apps.analysis.entity_embedding_job_runner.run_entity_embedding_pipeline",
        side_effect=_run,
    ), patch(
        "apps.analysis.entity_embedding_job_runner.count_actionable_summaries",
        side_effect=[0, 0, 0],
    ):
        result = process_queued_entity_embedding_jobs(
            limit=1, project=project, provider=FakeEmbeddingProvider()
        )
    assert result.succeeded == 1
    job.refresh_from_db()
    assert job.status == EntityEmbeddingRunJob.Status.SUCCEEDED
    assert get_active_entity_embedding_job_for_project(project) is None


@pytest.mark.django_db
def test_execute_running_partial_failure() -> None:
    project = _project("partial2")
    job, _ = create_queued_entity_embedding_job_for_project(project)
    job.mark_running()
    failed = EntityEmbeddingPipelineResult(
        selected=2,
        embedded=1,
        failed=1,
        failed_rows=[{"summary_id": str(uuid4()), "error_code": "boom"}],
    )
    with patch(
        "apps.analysis.entity_embedding_job_runner.run_entity_embedding_pipeline",
        return_value=failed,
    ), patch(
        "apps.analysis.entity_embedding_job_runner.count_actionable_summaries",
        return_value=1,
    ):
        ok, job = execute_claimed_entity_embedding_job(
            job, provider=FakeEmbeddingProvider()
        )
    assert ok is False
    assert job.status == EntityEmbeddingRunJob.Status.FAILED
    assert job.embedded == 1
    assert job.failed == 1
    assert job.metadata.get("partial_failure") is True


@pytest.mark.django_db
def test_follow_up_enqueue_when_rows_remain_after_success() -> None:
    project = _project("followup")
    job, _ = create_queued_entity_embedding_job_for_project(project)
    job.mark_running()
    ok_result = EntityEmbeddingPipelineResult(selected=1, embedded=1)
    with patch(
        "apps.analysis.entity_embedding_job_runner.run_entity_embedding_pipeline",
        return_value=ok_result,
    ), patch(
        "apps.analysis.entity_embedding_job_runner.count_actionable_summaries",
        side_effect=[0, 1],
    ):
        ok, job = execute_claimed_entity_embedding_job(
            job, provider=FakeEmbeddingProvider()
        )
    assert ok is True
    assert job.status == EntityEmbeddingRunJob.Status.SUCCEEDED
    follow = EntityEmbeddingRunJob.objects.exclude(pk=job.pk).get(project=project)
    assert follow.status == EntityEmbeddingRunJob.Status.QUEUED
    assert follow.metadata.get("reason") == "concurrent_summary_apply"


@pytest.mark.django_db
def test_diagnose_requires_postgres() -> None:
    if connection.vendor == "postgresql":
        pytest.skip("SQLite fail-closed assertion")
    with pytest.raises(CommandError, match="PostgreSQL"):
        call_command("diagnose_entity_summary_embeddings")


@pytest.mark.django_db
def test_sqlite_pipeline_fails_closed() -> None:
    if connection.vendor == "postgresql":
        pytest.skip("this assertion is for non-Postgres backends")
    project = _project("sqlite")
    _summary_for(project)
    with pytest.raises(EmbeddingBackendError, match="PostgreSQL"):
        run_entity_embedding_pipeline(
            project,
            cohort=load_production_embedding_cohort(),
            provider=FakeEmbeddingProvider(),
        )


@pytest.mark.django_db
def test_sqlite_cannot_store_vectors() -> None:
    if connection.vendor == "postgresql":
        pytest.skip("SQLite write-guard only")
    summary = _summary_for(_project("vec"))
    summary.embedding = [0.0] * 1024
    with pytest.raises(ValueError, match="PostgreSQL"):
        summary.save()


@pytest.mark.django_db
def test_global_fifo_includes_embedding_jobs() -> None:
    project = _project("fifo-emb")
    job, _ = create_queued_entity_embedding_job_for_project(project)
    selected = select_global_fifo_job()
    assert selected is not None
    assert selected.key == JOB_ENTITY_EMBEDDING
    assert selected.job.pk == job.pk


@pytest.mark.django_db
def test_stale_embedding_recovery() -> None:
    now = timezone.now()
    project = _project("stale-emb")
    job = EntityEmbeddingRunJob.objects.create(
        project=project,
        status=EntityEmbeddingRunJob.Status.RUNNING,
        started_at=now - timedelta(hours=2),
        **{
            "embedding_model_id": "m",
            "embedding_model_revision": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
            "embedding_dimensions": 1024,
            "embedding_normalization_version": "l2-v1",
            "embedding_input_prefix_policy": "query_colon",
            "embedding_max_input_tokens": 512,
            "embedding_truncation_policy": "tokenizer_head_v1",
            "embedding_pipeline_version": "entity-embedding-v1",
        },
    )
    recovered = recover_stale_jobs(now=now, worker_settings=_settings())
    assert job.pk in {item.pk for item in recovered}
    job.refresh_from_db()
    assert job.status == EntityEmbeddingRunJob.Status.FAILED
    assert job.error_code == STALE_WORKER_JOB


@pytest.mark.django_db
def test_backfill_command_dry_run() -> None:
    project = _project("backfill")
    _summary_for(project)
    stdout = StringIO()
    call_command("backfill_entity_summary_embeddings", "--dry-run", stdout=stdout)
    assert str(project.id) in stdout.getvalue()
    assert EntityEmbeddingRunJob.objects.filter(project=project).count() == 0


@pytest.mark.django_db
def test_backfill_command_enqueues() -> None:
    project = _project("backfill2")
    stdout = StringIO()
    call_command(
        "backfill_entity_summary_embeddings",
        "--project",
        str(project.id),
        stdout=stdout,
    )
    assert EntityEmbeddingRunJob.objects.filter(project=project).count() == 1
    assert "created=1" in stdout.getvalue()


@pytest.mark.django_db
def test_run_entity_embedding_jobs_command() -> None:
    project = _project("cli")
    create_queued_entity_embedding_job_for_project(project)
    fake = EntityEmbeddingPipelineResult(selected=0, skipped_current=0)
    stdout = StringIO()
    with patch(
        "apps.analysis.entity_embedding_job_runner.run_entity_embedding_pipeline",
        return_value=fake,
    ), patch(
        "apps.analysis.entity_embedding_job_runner.count_actionable_summaries",
        return_value=0,
    ):
        call_command("run_entity_embedding_jobs", "--once", stdout=stdout)
    assert "succeeded=1" in stdout.getvalue()


@pytest.mark.django_db(transaction=True)
def test_apply_enqueues_embedding_job() -> None:
    project = _project("apply-hook")
    meeting = Meeting.objects.create(project=project, title="A", sample_id="apply-hook")
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="S")
    entity = EntityDictionary.objects.create(
        project=project, canonical_name="LangGraph", category=EntityCategory.CONSTRAINT
    )
    from apps.analysis.entity_summary_export import export_meeting_entity_summaries
    from apps.analysis.models import EntityMention
    from apps.diarization.models import SpeakerTurn

    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        source_turn_id="t1",
        start_s=0.0,
        end_s=1.0,
        text="LangGraph",
    )
    EntityMention.objects.create(
        meeting=meeting,
        entity=entity,
        meeting_speaker=speaker,
        speaker_turn=turn,
        mention_text="LangGraph",
        normalized_text="LangGraph",
        category=EntityCategory.CONSTRAINT,
        pipeline_version="t",
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )
    export = export_meeting_entity_summaries(meeting)
    request = export.envelope.items[0]
    apply_entity_summaries(
        meeting,
        [
            EntitySummaryOutputItem(
                group_id=request.group_id,
                entity_id=request.entity_id,
                canonical_name=request.canonical_name,
                category=request.category,
                meeting_speaker_id=request.meeting_speaker_id,
                speaker_label=request.speaker_label,
                summary_text="Uses LangGraph.",
                relation_type="current_state",
                source_mention_ids=[request.mentions[0].mention_id],
            )
        ],
        export.items_by_group_id,
        dry_run=False,
    )
    assert EntityEmbeddingRunJob.objects.filter(project=project).exists()
