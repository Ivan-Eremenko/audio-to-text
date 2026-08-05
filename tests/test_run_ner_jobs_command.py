"""Focused tests for manage.py run_ner_jobs orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.analysis.models import MeetingAnalysisState, NerRunJob
from apps.analysis.ner_executor import (
    LiveNerExecutorError,
    LiveNerExecutorMetadata,
    LiveNerExecutorResult,
)
from apps.meetings.models import Meeting
from apps.projects.models import Project


@dataclass(frozen=True)
class _FakeNerRunResult:
    mentions_created: int = 3
    turns_matched: int = 2
    rows_read: int = 4
    rows_with_turn_id: int = 4
    pipeline_version: str = "web-live-ner-v1"
    model_id: str = "fake-model"
    warnings: tuple[str, ...] = ()


def _make_meeting(*, title: str = "Runner Meeting") -> Meeting:
    project = Project.objects.create(name=f"Project for {title}")
    return Meeting.objects.create(project=project, title=title)


def _queued_job(meeting: Meeting, **kwargs) -> NerRunJob:
    return NerRunJob.objects.create(meeting=meeting, **kwargs)


def _fake_success_result(meeting: Meeting) -> LiveNerExecutorResult:
    return LiveNerExecutorResult(
        run=_FakeNerRunResult(),
        metadata=LiveNerExecutorMetadata(
            chunks_total=2,
            chunks_processed=2,
            experiment_id="E2",
            prompt_version="writer-v1",
            model_id="fake-model",
            context_window=1,
            limit_turns=None,
            failed_chunks=0,
            latency_sec=0.12,
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
        ),
    )


def _call_run_ner_jobs(*, once: bool = True, limit: int | None = None) -> str:
    out = StringIO()
    kwargs: dict = {"stdout": out, "stderr": StringIO()}
    if once:
        kwargs["once"] = True
    if limit is not None:
        kwargs["limit"] = limit
    call_command("run_ner_jobs", **kwargs)
    return out.getvalue()


@pytest.mark.django_db
def test_no_queued_jobs_exits_successfully() -> None:
    output = _call_run_ner_jobs(once=True)
    assert "No queued NER jobs found." in output
    assert MeetingAnalysisState.objects.count() == 0
    assert NerRunJob.objects.count() == 0


@pytest.mark.django_db
def test_requires_once_flag() -> None:
    with pytest.raises(CommandError, match="--once"):
        call_command("run_ner_jobs", stdout=StringIO(), stderr=StringIO())


@pytest.mark.django_db
def test_invalid_limit_raises_and_does_not_claim() -> None:
    meeting = _make_meeting(title="Invalid Limit")
    job = _queued_job(meeting)

    with pytest.raises(CommandError, match="--limit must be >= 1"):
        call_command(
            "run_ner_jobs",
            once=True,
            limit=0,
            stdout=StringIO(),
            stderr=StringIO(),
        )

    job.refresh_from_db()
    assert job.status == NerRunJob.Status.QUEUED


@pytest.mark.django_db
def test_success_path_copies_counters_and_metadata(monkeypatch) -> None:
    meeting = _make_meeting(title="Success Path")
    job = _queued_job(meeting, experiment_id="E2", context_window=1)

    def _fake_executor(meeting_arg, **kwargs):
        assert meeting_arg.id == meeting.id
        assert kwargs["experiment_id"] == "E2"
        assert kwargs["allow_running"] is True
        assert kwargs["pipeline_version"] == job.pipeline_version
        # Meeting should already be running before executor is called.
        state = MeetingAnalysisState.objects.get(meeting=meeting)
        assert state.ner_status == MeetingAnalysisState.NerStatus.RUNNING
        assert state.metadata.get("ner_run_job_id") == str(job.id)
        return _fake_success_result(meeting)

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.run_live_ner_for_meeting",
        _fake_executor,
    )

    output = _call_run_ner_jobs(once=True)
    job.refresh_from_db()

    assert job.status == NerRunJob.Status.SUCCEEDED
    assert job.mentions_created == 3
    assert job.turns_matched == 2
    assert job.rows_read == 4
    assert job.rows_with_turn_id == 4
    assert job.chunks_total == 2
    assert job.chunks_processed == 2
    assert job.metadata.get("model_id") == "fake-model"
    assert job.metadata.get("prompt_version") == "writer-v1"
    assert job.metadata.get("prompt_tokens") == 10
    assert job.completed_at is not None
    assert "succeeded" in output
    assert "claimed=1 succeeded=1 failed=0" in output


@pytest.mark.django_db
def test_limit_processes_jobs_in_deterministic_order(monkeypatch) -> None:
    meeting_a = _make_meeting(title="A First")
    meeting_b = _make_meeting(title="B Second")
    meeting_c = _make_meeting(title="C Third")
    job_a = _queued_job(meeting_a)
    job_b = _queued_job(meeting_b)
    job_c = _queued_job(meeting_c)

    processed: list = []

    def _fake_executor(meeting_arg, **kwargs):
        processed.append(meeting_arg.id)
        return _fake_success_result(meeting_arg)

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.run_live_ner_for_meeting",
        _fake_executor,
    )

    _call_run_ner_jobs(once=True, limit=1)
    job_a.refresh_from_db()
    job_b.refresh_from_db()
    job_c.refresh_from_db()
    assert job_a.status == NerRunJob.Status.SUCCEEDED
    assert job_b.status == NerRunJob.Status.QUEUED
    assert job_c.status == NerRunJob.Status.QUEUED
    assert processed == [meeting_a.id]

    _call_run_ner_jobs(once=True, limit=2)
    job_b.refresh_from_db()
    job_c.refresh_from_db()
    assert job_b.status == NerRunJob.Status.SUCCEEDED
    assert job_c.status == NerRunJob.Status.SUCCEEDED
    assert processed == [meeting_a.id, meeting_b.id, meeting_c.id]


@pytest.mark.django_db
def test_domain_failure_marks_job_and_meeting_error(monkeypatch) -> None:
    meeting = _make_meeting(title="Domain Failure")
    job = _queued_job(meeting)

    def _boom(meeting_arg, **kwargs):
        raise LiveNerExecutorError(
            "Writer failed reading /Users/example/secret/model.bin"
        )

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.run_live_ner_for_meeting",
        _boom,
    )

    output = _call_run_ner_jobs(once=True)
    job.refresh_from_db()
    state = MeetingAnalysisState.objects.get(meeting=meeting)

    assert job.status == NerRunJob.Status.FAILED
    assert job.error_code == "LiveNerExecutorError"
    assert "/Users/" not in job.error_message
    assert "[path]" in job.error_message
    assert "model.bin" in job.metadata.get("raw_error_message", "")
    assert job.metadata.get("stage") == "executor"
    assert state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert "/Users/" not in state.error_message
    assert "[path]" in state.error_message
    assert "failed" in output
    assert "claimed=1 succeeded=0 failed=1" in output


@pytest.mark.django_db
def test_unexpected_exception_also_reaches_terminal_state(monkeypatch) -> None:
    meeting = _make_meeting(title="Unexpected Failure")
    job = _queued_job(meeting)

    def _boom(meeting_arg, **kwargs):
        raise RuntimeError("unexpected boom")

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.run_live_ner_for_meeting",
        _boom,
    )

    _call_run_ner_jobs(once=True)
    job.refresh_from_db()
    state = MeetingAnalysisState.objects.get(meeting=meeting)

    assert job.status == NerRunJob.Status.FAILED
    assert job.error_code == "RuntimeError"
    assert "unexpected boom" in job.error_message
    assert state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert job.status != NerRunJob.Status.RUNNING
    assert state.ner_status != MeetingAnalysisState.NerStatus.RUNNING


@pytest.mark.django_db
def test_claimed_job_does_not_remain_running_on_start_failure(monkeypatch) -> None:
    meeting = _make_meeting(title="Start Failure")
    job = _queued_job(meeting)

    def _fail_start(*args, **kwargs):
        raise RuntimeError("cannot start analysis state")

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.start_ner_run",
        _fail_start,
    )

    _call_run_ner_jobs(once=True)
    job.refresh_from_db()
    state = MeetingAnalysisState.objects.get(meeting=meeting)

    assert job.status == NerRunJob.Status.FAILED
    assert state.ner_status == MeetingAnalysisState.NerStatus.ERROR
