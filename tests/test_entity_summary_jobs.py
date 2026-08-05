"""Tests for EntitySummary job helpers and runner."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from django.contrib.auth import get_user_model
from django.core.management import call_command
from io import StringIO

from apps.analysis.entity_summary_job_runner import (
    process_queued_entity_summary_jobs,
)
from apps.analysis.entity_summary_jobs import (
    create_queued_entity_summary_job_for_meeting,
    get_active_entity_summary_job_for_meeting,
    set_queued_job_model_id,
)
from apps.analysis.entity_summary_pipeline import MeetingEntitySummaryRunResult
from apps.analysis.models import EntitySummaryRunJob
from apps.meetings.models import Meeting
from apps.projects.models import Project

User = get_user_model()


def _meeting(title: str = "ES Job Meeting") -> Meeting:
    project = Project.objects.create(name=f"P {title}")
    return Meeting.objects.create(project=project, title=title, sample_id=title)


@pytest.mark.django_db
def test_create_queued_stores_categories() -> None:
    meeting = _meeting("cats")
    user = User.objects.create_user(email="escat@example.com", password="password")
    job, created = create_queued_entity_summary_job_for_meeting(
        meeting,
        requested_by=user,
        categories=["metric", "constraint"],
    )
    assert created is True
    assert job.metadata["categories"] == ["metric", "constraint"]


@pytest.mark.django_db
def test_runner_passes_categories(monkeypatch) -> None:
    meeting = _meeting("run_cats")
    job, _ = create_queued_entity_summary_job_for_meeting(
        meeting,
        requested_by=None,
        categories=["metric"],
    )
    fake = MeetingEntitySummaryRunResult(
        ok=True,
        dry_run=False,
        triple_count=1,
        chunk_count=1,
        model_id="fake",
    )
    fake.apply = type("A", (), {"created": 1, "dry_run": False})()
    captured: dict = {}

    def _run(meeting_arg, **kwargs):
        captured.update(kwargs)
        return fake

    with patch(
        "apps.analysis.entity_summary_job_runner.run_meeting_entity_summaries",
        side_effect=_run,
    ):
        result = process_queued_entity_summary_jobs(limit=1, meeting=meeting)

    assert result.succeeded == 1
    assert captured["categories"] == ("metric",)
    job.refresh_from_db()
    assert job.metadata["categories"] == ["metric"]


@pytest.mark.django_db
def test_create_queued_reuses_active() -> None:
    meeting = _meeting("reuse")
    user = User.objects.create_user(email="es@example.com", password="password")
    first, created = create_queued_entity_summary_job_for_meeting(
        meeting, requested_by=user
    )
    assert created is True
    second, created_again = create_queued_entity_summary_job_for_meeting(
        meeting, requested_by=user
    )
    assert created_again is False
    assert second.id == first.id
    assert EntitySummaryRunJob.objects.filter(meeting=meeting).count() == 1


@pytest.mark.django_db
def test_set_queued_job_model_id() -> None:
    meeting = _meeting("model")
    job, _ = create_queued_entity_summary_job_for_meeting(
        meeting,
        requested_by=None,
    )
    set_queued_job_model_id(job, "my-model")
    job.refresh_from_db()
    assert job.metadata["requested_model_id"] == "my-model"


@pytest.mark.django_db
def test_runner_success_marks_job(monkeypatch) -> None:
    meeting = _meeting("run_ok")
    job, _ = create_queued_entity_summary_job_for_meeting(meeting, requested_by=None)
    set_queued_job_model_id(job, "fake")

    fake = MeetingEntitySummaryRunResult(
        ok=True,
        dry_run=False,
        triple_count=2,
        chunk_count=1,
        model_id="fake",
    )
    fake.apply = type("A", (), {"created": 2, "dry_run": False})()

    with patch(
        "apps.analysis.entity_summary_job_runner.run_meeting_entity_summaries",
        return_value=fake,
    ):
        result = process_queued_entity_summary_jobs(limit=1, meeting=meeting)

    assert result.claimed == 1
    assert result.succeeded == 1
    job.refresh_from_db()
    assert job.status == EntitySummaryRunJob.Status.SUCCEEDED
    assert job.summaries_created == 2
    assert get_active_entity_summary_job_for_meeting(meeting) is None


@pytest.mark.django_db
def test_runner_pipeline_failure_marks_failed() -> None:
    meeting = _meeting("run_fail")
    job, _ = create_queued_entity_summary_job_for_meeting(meeting, requested_by=None)

    fake = MeetingEntitySummaryRunResult(
        ok=False,
        dry_run=False,
        triple_count=1,
        chunk_count=1,
        error="chunk 0: boom",
    )
    with patch(
        "apps.analysis.entity_summary_job_runner.run_meeting_entity_summaries",
        return_value=fake,
    ):
        result = process_queued_entity_summary_jobs(limit=1, meeting=meeting)

    assert result.failed == 1
    job.refresh_from_db()
    assert job.status == EntitySummaryRunJob.Status.FAILED
    assert "boom" in job.error_message


@pytest.mark.django_db
def test_run_entity_summary_jobs_command() -> None:
    meeting = _meeting("cli_once")
    create_queued_entity_summary_job_for_meeting(meeting, requested_by=None)
    fake = MeetingEntitySummaryRunResult(
        ok=True,
        dry_run=False,
        triple_count=0,
        chunk_count=0,
        model_id="fake",
    )
    fake.apply = type("A", (), {"created": 0, "dry_run": False})()
    stdout = StringIO()
    with patch(
        "apps.analysis.entity_summary_job_runner.run_meeting_entity_summaries",
        return_value=fake,
    ):
        call_command("run_entity_summary_jobs", "--once", stdout=stdout)
    assert "succeeded=1" in stdout.getvalue()
