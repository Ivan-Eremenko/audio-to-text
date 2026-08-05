"""Focused tests for manage.py run_asr_jobs orchestration (mock executor; no Whisper)."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from django.core.management import call_command

from apps.analysis.models import MeetingAnalysisState
from apps.meetings.asr_executor import AsrExecutorError, run_asr_for_meeting
from apps.meetings.asr_jobs import create_queued_asr_job_for_meeting
from apps.meetings.models import AsrRunJob, Meeting
from apps.projects.models import Project


def _pipeline_payload() -> dict:
    return {
        "audio_file": "audio.wav",
        "model": "mock-whisper",
        "duration_s": 1.5,
        "transcription_time_s": 0.2,
        "rtf": 0.13,
        "text": "привет мир",
        "segments": [
            {
                "id": 0,
                "start": 0.0,
                "end": 1.5,
                "text": "привет мир",
                "speaker": "SPEAKER_00",
            }
        ],
        "diarization": {
            "run_id": "mock-diar-1",
            "status": "ok",
            "speaker_count": 1,
        },
    }


def _make_stub_meeting(tmp_path: Path, *, title: str = "ASR CLI Meeting") -> Meeting:
    project = Project.objects.create(name=f"Project for {title}")
    meeting = Meeting.objects.create(
        project=project,
        title=title,
        sample_id="asr_cli_stub",
        pipeline_metadata={"enable_diarization": True},
    )
    meeting_dir = tmp_path / "meetings" / str(meeting.id)
    meeting_dir.mkdir(parents=True)
    audio_path = meeting_dir / "audio.wav"
    audio_path.write_bytes(b"RIFF....WAVEfmt ")
    meeting.audio_file_path = str(audio_path.resolve())
    meeting.save(update_fields=["audio_file_path"])
    return meeting


def _mock_transcribe(payload: dict):
    def _transcribe(audio_path, output_dir=None, enable_diarization=True, **_kwargs):
        out = Path(output_dir) if output_dir else Path(audio_path).parent
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / f"{Path(audio_path).stem}.json"
        body = dict(payload)
        body["audio_file"] = Path(audio_path).name
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(body, handle)
        return body

    return _transcribe


def _call_run_asr_jobs(*, once: bool = True, limit: int | None = None) -> str:
    out = StringIO()
    kwargs: dict = {"stdout": out, "stderr": StringIO()}
    if once:
        kwargs["once"] = True
    if limit is not None:
        kwargs["limit"] = limit
    call_command("run_asr_jobs", **kwargs)
    return out.getvalue()


@pytest.mark.django_db
def test_no_queued_jobs_exits_successfully() -> None:
    output = _call_run_asr_jobs(once=True)
    assert "No queued ASR jobs found." in output
    assert AsrRunJob.objects.count() == 0
    assert MeetingAnalysisState.objects.count() == 0


@pytest.mark.django_db
def test_success_path_with_mocked_executor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _make_stub_meeting(tmp_path, title="CLI Success")
    job, created = create_queued_asr_job_for_meeting(meeting)
    assert created is True

    def _fake_executor(meeting_arg, **kwargs):
        return run_asr_for_meeting(
            meeting_arg,
            enable_diarization=kwargs.get("enable_diarization", True),
            transcribe_file=_mock_transcribe(_pipeline_payload()),
        )

    monkeypatch.setattr(
        "apps.meetings.asr_job_runner.run_asr_for_meeting",
        _fake_executor,
    )

    output = _call_run_asr_jobs(once=True)
    job.refresh_from_db()

    assert job.status == AsrRunJob.Status.SUCCEEDED
    assert job.completed_at is not None
    assert job.metadata.get("asr_model") == "mock-whisper"
    assert "succeeded" in output
    assert "claimed=1 succeeded=1 failed=0" in output


@pytest.mark.django_db
def test_domain_failure_marks_job_failed_not_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _make_stub_meeting(tmp_path, title="CLI Failure")
    job, _ = create_queued_asr_job_for_meeting(meeting)

    def _boom(*_args, **_kwargs):
        raise AsrExecutorError(
            "Writer failed reading /Users/example/secret/model.bin"
        )

    monkeypatch.setattr(
        "apps.meetings.asr_job_runner.run_asr_for_meeting",
        _boom,
    )

    output = _call_run_asr_jobs(once=True)
    job.refresh_from_db()

    assert job.status == AsrRunJob.Status.FAILED
    assert job.status != AsrRunJob.Status.RUNNING
    assert job.error_code == "AsrExecutorError"
    assert "/Users/" not in job.error_message
    assert "[path]" in job.error_message
    assert "failed" in output
    assert "claimed=1 succeeded=0 failed=1" in output
    assert not MeetingAnalysisState.objects.filter(meeting=meeting).exists()
