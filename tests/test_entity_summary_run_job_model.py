"""Focused tests for the EntitySummaryRunJob operational job model."""

from __future__ import annotations

import pytest
from django.contrib.auth import get_user_model
from django.db import IntegrityError, transaction
from django.db.models import Q

from apps.analysis.models import EntitySummaryRunJob
from apps.meetings.models import Meeting
from apps.projects.models import Project

User = get_user_model()


def _make_meeting(*, title: str = "Entity Summary Job Meeting") -> Meeting:
    project = Project.objects.create(name=f"Project for {title}")
    return Meeting.objects.create(project=project, title=title)


def _assert_cannot_create_active_job(meeting: Meeting, *, status: str) -> None:
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            EntitySummaryRunJob.objects.create(meeting=meeting, status=status)


@pytest.mark.django_db
def test_entity_summary_run_job_defaults() -> None:
    meeting = _make_meeting()
    job = EntitySummaryRunJob.objects.create(meeting=meeting)

    assert job.status == EntitySummaryRunJob.Status.QUEUED
    assert job.triples_total == 0
    assert job.chunks_total == 0
    assert job.chunks_processed == 0
    assert job.summaries_created == 0
    assert job.error_code == ""
    assert job.error_message == ""
    assert job.metadata == {}
    assert job.started_at is None
    assert job.completed_at is None
    assert job.is_active is True


@pytest.mark.django_db
def test_uniq_active_entity_summary_job_per_meeting() -> None:
    meeting = _make_meeting(title="Active Summary Job Meeting")
    EntitySummaryRunJob.objects.create(
        meeting=meeting,
        status=EntitySummaryRunJob.Status.QUEUED,
    )

    _assert_cannot_create_active_job(
        meeting, status=EntitySummaryRunJob.Status.QUEUED
    )

    EntitySummaryRunJob.objects.filter(meeting=meeting).update(
        status=EntitySummaryRunJob.Status.RUNNING
    )
    _assert_cannot_create_active_job(
        meeting, status=EntitySummaryRunJob.Status.QUEUED
    )
    _assert_cannot_create_active_job(
        meeting, status=EntitySummaryRunJob.Status.RUNNING
    )


@pytest.mark.django_db
@pytest.mark.parametrize(
    "terminal_status",
    [EntitySummaryRunJob.Status.SUCCEEDED, EntitySummaryRunJob.Status.FAILED],
)
def test_new_job_allowed_after_terminal_status(terminal_status: str) -> None:
    meeting = _make_meeting(title=f"Terminal {terminal_status}")
    EntitySummaryRunJob.objects.create(meeting=meeting, status=terminal_status)

    next_job = EntitySummaryRunJob.objects.create(
        meeting=meeting,
        status=EntitySummaryRunJob.Status.QUEUED,
    )
    assert next_job.is_active is True
    assert (
        EntitySummaryRunJob.objects.filter(meeting=meeting)
        .filter(
            Q(status=EntitySummaryRunJob.Status.QUEUED)
            | Q(status=EntitySummaryRunJob.Status.RUNNING)
        )
        .count()
        == 1
    )


@pytest.mark.django_db
def test_mark_running_and_succeeded() -> None:
    meeting = _make_meeting()
    user = User.objects.create_user(email="esum@example.com", password="password")
    job = EntitySummaryRunJob.objects.create(meeting=meeting, requested_by=user)
    job.mark_running()
    job.refresh_from_db()
    assert job.status == EntitySummaryRunJob.Status.RUNNING
    assert job.started_at is not None

    job.mark_succeeded(
        summaries_created=3,
        metadata={"triples_total": 3, "chunks_total": 1, "chunks_processed": 1},
    )
    job.refresh_from_db()
    assert job.status == EntitySummaryRunJob.Status.SUCCEEDED
    assert job.summaries_created == 3
    assert job.triples_total == 3
    assert job.chunks_processed == 1
    assert job.completed_at is not None
    assert "duration_sec" in (job.metadata or {})


@pytest.mark.django_db
def test_mark_failed_sanitizes_message() -> None:
    meeting = _make_meeting()
    job = EntitySummaryRunJob.objects.create(meeting=meeting)
    job.mark_running()
    job.mark_failed(RuntimeError("boom /tmp/secret/path failed"))
    job.refresh_from_db()
    assert job.status == EntitySummaryRunJob.Status.FAILED
    assert job.error_code == "RuntimeError"
    assert "[path]" in job.error_message
    assert (job.metadata or {}).get("raw_error_message")
