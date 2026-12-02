"""Focused HTTP/unit tests for Web ASR UI surfaces (no Whisper)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from django.contrib.messages import get_messages
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from apps.analysis.models import MeetingAnalysisState
from apps.analysis.ner_ui import (
    annotate_meeting_ner_actions,
    annotate_pipeline_next_step,
    pipeline_next_step_for_meeting,
)
from apps.diarization.models import SpeakerTurn
from apps.meetings.asr_job_runner import process_queued_asr_jobs
from apps.meetings.asr_jobs import create_queued_asr_job_for_meeting
from apps.meetings.asr_ui import annotate_meeting_asr_actions
from apps.meetings.models import AsrRunJob, Meeting
from apps.projects.models import Project
from tests.test_permission_matrix import build_permission_matrix_fixture

_TINY_WAV = (
    b"RIFF$\x00\x00\x00WAVEfmt "
    b"\x10\x00\x00\x00\x01\x00\x01\x00"
    b"D\xac\x00\x00\x88X\x01\x00"
    b"\x02\x00\x10\x00data\x00\x00\x00\x00"
)
SAMPLE_PATH = Path("datasets/samples/Purchase_meeting.json")


def _login(client, user) -> None:
    client.force_login(user)


def _make_audio_stub(
    tmp_path: Path,
    *,
    project: Project,
    title: str = "ASR UI Stub",
    sample_id: str = "asr_ui_stub",
) -> Meeting:
    meeting = Meeting.objects.create(
        project=project,
        title=title,
        sample_id=sample_id,
        pipeline_metadata={"enable_diarization": True},
    )
    meeting_dir = tmp_path / "meetings" / str(meeting.id)
    meeting_dir.mkdir(parents=True)
    audio_path = meeting_dir / "audio.wav"
    audio_path.write_bytes(_TINY_WAV)
    meeting.audio_file_path = str(audio_path.resolve())
    meeting.save(update_fields=["audio_file_path"])
    return meeting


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


def _detail_url(meeting_id) -> str:
    return reverse("meetings:detail", args=[meeting_id])


def _start_url(meeting_id) -> str:
    return reverse("meetings:start_meeting_asr", args=[meeting_id])


def _status_url(meeting_id) -> str:
    return reverse("meetings:meeting_asr_status", args=[meeting_id])


@pytest.mark.django_db
def test_editor_stub_shows_run_asr_not_live_ner(client, tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project)
    _login(client, fixture.users["pm"])

    response = client.get(_detail_url(meeting.id))
    assert response.status_code == 200
    content = response.content.decode()
    assert 'data-asr-action="1"' in content
    assert "Run ASR" in content
    assert 'id="asr-ctrl"' in content
    assert 'data-live-ner-action="1"' not in content
    assert "Run live NER" not in content
    assert "No transcript yet — run ASR" in content


@pytest.mark.django_db
def test_start_asr_queues_and_second_start_reuses(client, tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="reuse")
    _login(client, fixture.users["pm"])

    first = client.post(
        _start_url(meeting.id),
        {"next": _detail_url(meeting.id)},
    )
    assert first.status_code == 302
    job = AsrRunJob.objects.get(meeting=meeting)
    assert job.status == AsrRunJob.Status.QUEUED

    second = client.post(
        _start_url(meeting.id),
        {"next": _detail_url(meeting.id)},
    )
    assert second.status_code == 302
    assert AsrRunJob.objects.filter(meeting=meeting).count() == 1

    detail = client.get(_detail_url(meeting.id))
    content = detail.content.decode()
    assert 'data-process-asr-job="1"' not in content
    assert "Process ASR job" not in content
    assert 'data-asr-job-status="queued"' in content
    assert 'data-job-poll="1"' in content
    assert "job-run" in content
    assert "is-queued" in content
    assert "Status updates automatically." in content


@pytest.mark.django_db
def test_process_asr_with_mock_executor_shows_ner_panel(
    client,
    tmp_path,
    monkeypatch,
) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="process")
    create_queued_asr_job_for_meeting(meeting, requested_by=fixture.users["pm"])
    _login(client, fixture.users["pm"])

    class _FakeTranscriber:
        def __init__(self, enable_diarization=True, **_kwargs):
            self.enable_diarization = enable_diarization

        def transcribe_file(self, audio_path, output_dir=None, **_kwargs):
            return _mock_transcribe(_pipeline_payload())(
                audio_path,
                output_dir=output_dir,
            )

    monkeypatch.setattr(
        "apps.meetings.asr_executor._import_audio_transcriber",
        lambda: _FakeTranscriber,
    )

    result = process_queued_asr_jobs(limit=1, meeting=meeting)
    assert result.claimed == 1
    assert result.succeeded == 1

    meeting.refresh_from_db()
    assert SpeakerTurn.objects.filter(meeting=meeting).exists()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    job = AsrRunJob.objects.get(meeting=meeting)
    assert job.status == AsrRunJob.Status.SUCCEEDED

    detail = client.get(_detail_url(meeting.id))
    content = detail.content.decode()
    assert 'data-live-ner-action="1"' in content
    assert "Run live NER" in content
    assert 'data-asr-action="1"' not in content


@pytest.mark.django_db
def test_viewer_cannot_start_or_process_asr(client, tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    # viewer_full can see any project meeting; plain viewer is participant-scoped.
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="viewer")
    _login(client, fixture.users["viewer_full"])

    detail = client.get(_detail_url(meeting.id))
    assert detail.status_code == 200
    content = detail.content.decode()
    assert 'data-asr-action="1"' not in content
    assert 'data-process-asr-job="1"' not in content
    assert 'data-asr-chip=' in content or "ASR pending" in content

    start = client.post(_start_url(meeting.id), {"next": _detail_url(meeting.id)})
    assert start.status_code == 403
    assert AsrRunJob.objects.filter(meeting=meeting).count() == 0

    create_queued_asr_job_for_meeting(meeting, requested_by=fixture.users["pm"])
    status = client.get(_status_url(meeting.id))
    assert status.status_code == 200
    assert 'data-asr-job-status="queued"' in status.content.decode()

    from django.urls import NoReverseMatch

    with pytest.raises(NoReverseMatch):
        reverse("meetings:process_meeting_asr", args=[meeting.id])
    assert AsrRunJob.objects.get(meeting=meeting).status == AsrRunJob.Status.QUEUED


@pytest.mark.django_db
def test_failed_job_shows_retry_and_sanitized_error(client, tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="failed")
    job = AsrRunJob.objects.create(
        meeting=meeting,
        requested_by=fixture.users["pm"],
        status=AsrRunJob.Status.FAILED,
        error_code="AsrExecutorError",
        error_message="ML dependencies missing at /secret/path/model",
    )
    # Simulate sanitized storage as mark_failed would.
    job.error_message = "ML dependencies missing at [path]"
    job.save(update_fields=["error_message"])

    _login(client, fixture.users["pm"])
    detail = client.get(_detail_url(meeting.id))
    content = detail.content.decode()
    assert "Retry ASR" in content
    assert 'data-asr-action="1"' in content
    assert "Last ASR error" in content
    assert "[path]" in content
    assert "/secret/path" not in content


@pytest.mark.django_db
def test_process_asr_http_failure_shows_retry(client, tmp_path, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="http_fail")
    create_queued_asr_job_for_meeting(meeting, requested_by=fixture.users["pm"])
    _login(client, fixture.users["pm"])

    def _boom(*_args, **_kwargs):
        from apps.meetings.asr_executor import AsrExecutorError

        raise AsrExecutorError(
            "Audio file not found at /home/user/secret/audio.wav"
        )

    monkeypatch.setattr(
        "apps.meetings.asr_job_runner.run_asr_for_meeting",
        _boom,
    )

    result = process_queued_asr_jobs(limit=1, meeting=meeting)
    assert result.claimed == 1
    assert result.failed == 1

    job = AsrRunJob.objects.get(meeting=meeting)
    assert job.status == AsrRunJob.Status.FAILED
    assert job.status != AsrRunJob.Status.RUNNING
    assert "/Users/" not in (job.error_message or "")

    detail = client.get(_detail_url(meeting.id))
    content = detail.content.decode()
    assert "Retry ASR" in content
    assert 'data-asr-action="1"' in content
    assert "[path]" in content or "Audio file not found" in content


@pytest.mark.django_db
def test_retry_after_failed_creates_new_queued_job(client, tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="retry_new")
    AsrRunJob.objects.create(
        meeting=meeting,
        requested_by=fixture.users["pm"],
        status=AsrRunJob.Status.FAILED,
        error_code="AsrExecutorError",
        error_message="previous failure at [path]",
    )
    _login(client, fixture.users["pm"])

    response = client.post(
        _start_url(meeting.id),
        {"next": _detail_url(meeting.id)},
    )
    assert response.status_code == 302
    assert AsrRunJob.objects.filter(meeting=meeting).count() == 2
    active = AsrRunJob.objects.get(
        meeting=meeting,
        status=AsrRunJob.Status.QUEUED,
    )
    assert active.is_active is True


@pytest.mark.django_db
def test_pipeline_next_step_asr_kinds(tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="pipe")
    user = fixture.users["pm"]

    annotate_meeting_asr_actions(user, meeting)
    annotate_meeting_ner_actions(user, meeting)
    step = pipeline_next_step_for_meeting(user, meeting)
    assert step.kind == "asr_run"

    job, _ = create_queued_asr_job_for_meeting(meeting, requested_by=user)
    annotate_meeting_asr_actions(user, meeting)
    step = pipeline_next_step_for_meeting(user, meeting)
    assert step.kind == "asr_queued"

    job.status = AsrRunJob.Status.RUNNING
    job.save(update_fields=["status"])
    annotate_meeting_asr_actions(user, meeting)
    step = pipeline_next_step_for_meeting(user, meeting)
    assert step.kind == "asr_running"

    # After transcript exists, fall through to NER run.
    job.status = AsrRunJob.Status.SUCCEEDED
    job.save(update_fields=["status"])
    SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t0",
        start_s=0.0,
        end_s=1.0,
        text="hello",
    )
    MeetingAnalysisState.objects.create(
        meeting=meeting,
        ner_status=MeetingAnalysisState.NerStatus.PENDING,
    )
    meeting.refresh_from_db()
    annotate_meeting_asr_actions(user, meeting)
    annotate_meeting_ner_actions(user, meeting)
    annotate_pipeline_next_step(user, meeting)
    assert meeting.pipeline_next_step_kind == "run"
    assert meeting.show_live_ner_button is True


@pytest.mark.django_db
def test_pipeline_next_step_asr_retry_and_blocked(tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    editor = fixture.users["pm"]
    viewer = fixture.users["viewer_full"]

    # Failed ASR → editor gets asr_retry with sanitized error note.
    failed_meeting = _make_audio_stub(
        tmp_path,
        project=fixture.project,
        sample_id="pipe_retry",
        title="Pipe Retry",
    )
    AsrRunJob.objects.create(
        meeting=failed_meeting,
        requested_by=editor,
        status=AsrRunJob.Status.FAILED,
        error_code="AsrExecutorError",
        error_message="Failed reading [path]",
        metadata={"raw_error_message": "Failed reading /secret/audio.wav"},
    )
    annotate_meeting_asr_actions(editor, failed_meeting)
    step = pipeline_next_step_for_meeting(editor, failed_meeting)
    assert step.kind == "asr_retry"
    assert step.label == "Retry ASR"
    assert "[path]" in (step.note or "")
    assert "/secret/" not in (step.note or "")

    # Editor, no audio, no transcript → asr_blocked (upload first).
    no_audio = Meeting.objects.create(
        project=fixture.project,
        title="No Audio Stub",
        sample_id="pipe_no_audio",
    )
    annotate_meeting_asr_actions(editor, no_audio)
    step = pipeline_next_step_for_meeting(editor, no_audio)
    assert step.kind == "asr_blocked"
    assert step.label == "Upload audio first"

    # Viewer with audio stub, no transcript → asr_blocked (waiting).
    viewer_meeting = _make_audio_stub(
        tmp_path,
        project=fixture.project,
        sample_id="pipe_viewer",
        title="Pipe Viewer",
    )
    annotate_meeting_asr_actions(viewer, viewer_meeting)
    step = pipeline_next_step_for_meeting(viewer, viewer_meeting)
    assert step.kind == "asr_blocked"
    assert step.label == "Waiting for ASR"


@pytest.mark.django_db
def test_upload_flash_points_to_run_asr(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["pm"])

    response = client.post(
        reverse("core:upload_meeting"),
        {
            "upload_audio": "1",
            "project": str(fixture.project.id),
            "title": "Upload Flash",
            "sample_id": "upload_flash",
            "enable_diarization": "on",
            "audio": SimpleUploadedFile("sample.wav", _TINY_WAV, content_type="audio/wav"),
        },
    )
    assert response.status_code == 302
    texts = [str(m) for m in get_messages(response.wsgi_request)]
    assert any("Next: Run ASR on the meeting page." in t for t in texts)
    assert not any("not wired" in t for t in texts)


@pytest.mark.django_db
def test_telemost_import_still_shows_ner(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["pm"])

    response = client.post(
        reverse("core:upload_meeting"),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "meeting_title": "Telemost Import ASR UI",
            "sample_id": "telemost_asr_ui",
            "transcript_file": SimpleUploadedFile(
                "telemost_standup_bi.txt",
                Path("tests/fixtures/telemost_standup_bi.txt").read_bytes(),
                content_type="text/plain",
            ),
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.filter(title="Telemost Import ASR UI").first()
    if meeting is None:
        meeting = Meeting.objects.get(sample_id="telemost_asr_ui")
    detail = client.get(_detail_url(meeting.id))
    content = detail.content.decode()
    assert 'data-live-ner-action="1"' in content or "Run live NER" in content
    assert 'data-asr-action="1"' not in content
