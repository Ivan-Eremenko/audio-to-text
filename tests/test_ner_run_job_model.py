"""Focused tests for the NerRunJob operational job model."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from django.contrib.auth import get_user_model
from django.db import IntegrityError, transaction
from django.db.models import Q

from apps.analysis.models import MeetingAnalysisState, NerRunJob
from apps.meetings.models import Meeting
from apps.projects.models import Project

User = get_user_model()


@dataclass(frozen=True)
class _FakeNerRunResult:
    mentions_created: int
    turns_matched: int
    rows_read: int
    rows_with_turn_id: int


def _make_meeting(*, title: str = "NER Job Meeting") -> Meeting:
    project = Project.objects.create(name=f"Project for {title}")
    return Meeting.objects.create(project=project, title=title)


def _assert_cannot_create_active_job(meeting: Meeting, *, status: str) -> None:
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            NerRunJob.objects.create(meeting=meeting, status=status)


@pytest.mark.django_db
def test_ner_run_job_defaults() -> None:
    meeting = _make_meeting()
    job = NerRunJob.objects.create(meeting=meeting)

    assert job.status == NerRunJob.Status.QUEUED
    assert job.experiment_id == "E5"
    assert job.pipeline_version == "web-live-ner-v1"
    assert job.review_threshold == 0.70
    assert job.context_window == 1
    assert job.context_mode == "history"
    assert job.history_full_threshold == 10
    assert job.history_recent_full == 5
    assert job.limit_turns is None
    assert job.error_code == ""
    assert job.error_message == ""
    assert job.mentions_created == 0
    assert job.turns_matched == 0
    assert job.rows_read == 0
    assert job.rows_with_turn_id == 0
    assert job.chunks_total == 0
    assert job.chunks_processed == 0
    assert job.metadata == {}
    assert job.started_at is None
    assert job.completed_at is None
    assert job.is_active is True
    assert job.created_at is not None
    assert job.updated_at is not None


@pytest.mark.django_db
def test_uniq_active_ner_job_per_meeting_blocks_queued_and_running() -> None:
    meeting = _make_meeting(title="Active Job Meeting")
    NerRunJob.objects.create(meeting=meeting, status=NerRunJob.Status.QUEUED)

    _assert_cannot_create_active_job(meeting, status=NerRunJob.Status.QUEUED)

    NerRunJob.objects.filter(meeting=meeting).update(status=NerRunJob.Status.RUNNING)
    _assert_cannot_create_active_job(meeting, status=NerRunJob.Status.QUEUED)
    _assert_cannot_create_active_job(meeting, status=NerRunJob.Status.RUNNING)


@pytest.mark.django_db
@pytest.mark.parametrize(
    "terminal_status",
    [NerRunJob.Status.SUCCEEDED, NerRunJob.Status.FAILED],
)
def test_new_job_allowed_after_terminal_status(terminal_status: str) -> None:
    meeting = _make_meeting(title=f"Terminal {terminal_status}")
    NerRunJob.objects.create(meeting=meeting, status=terminal_status)

    next_job = NerRunJob.objects.create(meeting=meeting, status=NerRunJob.Status.QUEUED)
    assert next_job.is_active is True
    assert (
        NerRunJob.objects.filter(meeting=meeting)
        .filter(Q(status=NerRunJob.Status.QUEUED) | Q(status=NerRunJob.Status.RUNNING))
        .count()
        == 1
    )


@pytest.mark.django_db
def test_mark_running_sets_started_at_and_clears_errors() -> None:
    meeting = _make_meeting(title="Mark Running")
    job = NerRunJob.objects.create(
        meeting=meeting,
        error_code="PREV",
        error_message="previous failure",
        metadata={"raw_error_message": "old"},
    )

    job.mark_running()
    job.refresh_from_db()

    assert job.status == NerRunJob.Status.RUNNING
    assert job.started_at is not None
    assert job.error_code == ""
    assert job.error_message == ""
    assert job.is_active is True
    # Helpers must not touch MeetingAnalysisState.
    assert not MeetingAnalysisState.objects.filter(meeting=meeting).exists()


@pytest.mark.django_db
def test_mark_succeeded_copies_counters_from_result() -> None:
    meeting = _make_meeting(title="Mark Succeeded")
    user = User.objects.create_user(email="ner-job@example.com", password="password")
    job = NerRunJob.objects.create(meeting=meeting, requested_by=user)
    job.mark_running()

    result = _FakeNerRunResult(
        mentions_created=7,
        turns_matched=5,
        rows_read=9,
        rows_with_turn_id=8,
    )
    job.mark_succeeded(
        result=result,
        metadata={
            "model_id": "fake-model",
            "chunks_total": 4,
            "chunks_processed": 4,
        },
    )
    job.refresh_from_db()

    assert job.status == NerRunJob.Status.SUCCEEDED
    assert job.completed_at is not None
    assert job.mentions_created == 7
    assert job.turns_matched == 5
    assert job.rows_read == 9
    assert job.rows_with_turn_id == 8
    assert job.chunks_total == 4
    assert job.chunks_processed == 4
    assert job.metadata.get("model_id") == "fake-model"
    assert "duration_sec" in job.metadata
    assert job.metadata["duration_sec"] >= 0
    assert job.is_active is False
    assert not MeetingAnalysisState.objects.filter(meeting=meeting).exists()


@pytest.mark.django_db
def test_mark_failed_sanitizes_paths_and_keeps_raw_in_metadata() -> None:
    meeting = _make_meeting(title="Mark Failed")
    job = NerRunJob.objects.create(meeting=meeting)
    job.mark_running()

    raw = "Failed reading /Users/example/Projects/data/preds.jsonl"
    job.mark_failed("PROVIDER_ERROR", message=raw, metadata={"provider": "lmstudio"})
    job.refresh_from_db()

    assert job.status == NerRunJob.Status.FAILED
    assert job.completed_at is not None
    assert job.error_code == "PROVIDER_ERROR"
    assert "/Users/" not in job.error_message
    assert "[path]" in job.error_message
    assert job.metadata.get("provider") == "lmstudio"
    assert job.metadata.get("raw_error_message") == raw
    assert job.is_active is False


@pytest.mark.django_db
def test_mark_failed_from_exception_uses_class_name() -> None:
    meeting = _make_meeting(title="Mark Failed Exc")
    job = NerRunJob.objects.create(meeting=meeting)

    job.mark_failed(RuntimeError("boom from /tmp/secret/model.bin"))
    job.refresh_from_db()

    assert job.status == NerRunJob.Status.FAILED
    assert job.error_code == "RuntimeError"
    assert "[path]" in job.error_message
    assert "/tmp/" not in job.error_message
    assert "boom" in job.error_message
    assert "model.bin" in job.metadata.get("raw_error_message", "")


@pytest.mark.django_db
def test_review_threshold_constraint() -> None:
    meeting = _make_meeting(title="Threshold Constraint")
    with pytest.raises(IntegrityError):
        NerRunJob.objects.create(meeting=meeting, review_threshold=1.5)


@pytest.mark.django_db
def test_limit_turns_constraint() -> None:
    meeting = _make_meeting(title="Limit Turns Constraint")
    with pytest.raises(IntegrityError):
        NerRunJob.objects.create(meeting=meeting, limit_turns=0)


@pytest.mark.django_db
def test_context_window_nonnegative_via_full_clean() -> None:
    """PositiveSmallIntegerField rejects negatives at the field level before DB."""
    meeting = _make_meeting(title="Context Window Constraint")
    job = NerRunJob(meeting=meeting, context_window=-1)
    with pytest.raises(Exception):
        job.full_clean()
