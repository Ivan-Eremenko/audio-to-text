"""Focused tests for the AsrRunJob operational job model."""

from __future__ import annotations

import pytest
from django.contrib.auth import get_user_model
from django.db import IntegrityError, transaction
from django.db.models import Q

from apps.analysis.models import MeetingAnalysisState
from apps.meetings.models import AsrRunJob, Meeting
from apps.projects.models import Project

User = get_user_model()


def _make_meeting(*, title: str = "ASR Job Meeting") -> Meeting:
    project = Project.objects.create(name=f"Project for {title}")
    return Meeting.objects.create(project=project, title=title)


def _assert_cannot_create_active_job(meeting: Meeting, *, status: str) -> None:
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            AsrRunJob.objects.create(meeting=meeting, status=status)


@pytest.mark.django_db
def test_asr_run_job_defaults() -> None:
    meeting = _make_meeting()
    job = AsrRunJob.objects.create(meeting=meeting)

    assert job.status == AsrRunJob.Status.QUEUED
    assert job.enable_diarization is True
    assert job.error_code == ""
    assert job.error_message == ""
    assert job.metadata == {}
    assert job.started_at is None
    assert job.completed_at is None
    assert job.is_active is True
    assert job.created_at is not None
    assert job.updated_at is not None


@pytest.mark.django_db
def test_uniq_active_asr_job_per_meeting_blocks_queued_and_running() -> None:
    meeting = _make_meeting(title="Active ASR Job Meeting")
    AsrRunJob.objects.create(meeting=meeting, status=AsrRunJob.Status.QUEUED)

    _assert_cannot_create_active_job(meeting, status=AsrRunJob.Status.QUEUED)

    AsrRunJob.objects.filter(meeting=meeting).update(status=AsrRunJob.Status.RUNNING)
    _assert_cannot_create_active_job(meeting, status=AsrRunJob.Status.QUEUED)
    _assert_cannot_create_active_job(meeting, status=AsrRunJob.Status.RUNNING)


@pytest.mark.django_db
@pytest.mark.parametrize(
    "terminal_status",
    [AsrRunJob.Status.SUCCEEDED, AsrRunJob.Status.FAILED],
)
def test_new_job_allowed_after_terminal_status(terminal_status: str) -> None:
    meeting = _make_meeting(title=f"Terminal ASR {terminal_status}")
    AsrRunJob.objects.create(meeting=meeting, status=terminal_status)

    next_job = AsrRunJob.objects.create(
        meeting=meeting,
        status=AsrRunJob.Status.QUEUED,
    )
    assert next_job.is_active is True
    assert (
        AsrRunJob.objects.filter(meeting=meeting)
        .filter(
            Q(status=AsrRunJob.Status.QUEUED) | Q(status=AsrRunJob.Status.RUNNING)
        )
        .count()
        == 1
    )


@pytest.mark.django_db
def test_mark_running_sets_started_at_and_clears_errors() -> None:
    meeting = _make_meeting(title="ASR Mark Running")
    job = AsrRunJob.objects.create(
        meeting=meeting,
        error_code="PREV",
        error_message="previous failure",
        metadata={"raw_error_message": "old"},
    )

    job.mark_running()
    job.refresh_from_db()

    assert job.status == AsrRunJob.Status.RUNNING
    assert job.started_at is not None
    assert job.error_code == ""
    assert job.error_message == ""
    assert job.is_active is True
    # Helpers must not touch MeetingAnalysisState.
    assert not MeetingAnalysisState.objects.filter(meeting=meeting).exists()


@pytest.mark.django_db
def test_mark_succeeded_merges_optional_metadata() -> None:
    meeting = _make_meeting(title="ASR Mark Succeeded")
    user = User.objects.create_user(email="asr-job@example.com", password="password")
    job = AsrRunJob.objects.create(meeting=meeting, requested_by=user)
    job.mark_running()

    job.mark_succeeded(
        metadata={
            "asr_model": "mock-whisper",
            "diarization_status": "ok",
        },
    )
    job.refresh_from_db()

    assert job.status == AsrRunJob.Status.SUCCEEDED
    assert job.completed_at is not None
    assert job.metadata.get("asr_model") == "mock-whisper"
    assert job.metadata.get("diarization_status") == "ok"
    assert "duration_sec" in job.metadata
    assert job.metadata["duration_sec"] >= 0
    assert job.is_active is False
    assert not MeetingAnalysisState.objects.filter(meeting=meeting).exists()


@pytest.mark.django_db
def test_mark_failed_sanitizes_paths_and_keeps_raw_in_metadata() -> None:
    meeting = _make_meeting(title="ASR Mark Failed")
    job = AsrRunJob.objects.create(meeting=meeting)
    job.mark_running()

    raw = "Failed reading /Users/example/Projects/data/audio.wav"
    job.mark_failed("ASR_EXECUTOR_ERROR", message=raw, metadata={"stage": "executor"})
    job.refresh_from_db()

    assert job.status == AsrRunJob.Status.FAILED
    assert job.completed_at is not None
    assert job.error_code == "ASR_EXECUTOR_ERROR"
    assert "/Users/" not in job.error_message
    assert "[path]" in job.error_message
    assert job.metadata.get("stage") == "executor"
    assert job.metadata.get("raw_error_message") == raw
    assert job.is_active is False


@pytest.mark.django_db
def test_mark_failed_from_exception_uses_class_name() -> None:
    meeting = _make_meeting(title="ASR Mark Failed Exc")
    job = AsrRunJob.objects.create(meeting=meeting)

    job.mark_failed(RuntimeError("boom from /tmp/secret/model.bin"))
    job.refresh_from_db()

    assert job.status == AsrRunJob.Status.FAILED
    assert job.error_code == "RuntimeError"
    assert "[path]" in job.error_message
    assert "/tmp/" not in job.error_message
    assert "boom" in job.error_message
    assert "model.bin" in job.metadata.get("raw_error_message", "")
