"""Unit tests for ASR executor (mocked AudioTranscriber; no Whisper)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from apps.analysis.models import EntityCategory, EntityMention, MeetingAnalysisState
from apps.diarization.models import DiarizationRun, SpeakerTurn, TranscriptSegment
from apps.meetings.asr_executor import (
    AsrExecutorError,
    run_asr_for_meeting,
)
from apps.meetings.asr_job_runner import (
    execute_claimed_asr_job,
    process_queued_asr_jobs,
)
from apps.meetings.asr_jobs import create_queued_asr_job_for_meeting
from apps.meetings.models import AsrRunJob, Meeting
from apps.projects.models import Project


def _pipeline_payload(
    *,
    audio_name: str = "audio.wav",
    diarization: dict | None = None,
    model: str = "mock-whisper",
) -> dict:
    payload: dict = {
        "audio_file": audio_name,
        "model": model,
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
    }
    if diarization is not None:
        payload["diarization"] = diarization
    else:
        payload["diarization"] = {
            "run_id": "mock-diar-1",
            "status": "ok",
            "speaker_count": 1,
        }
    return payload


def _make_stub_meeting(tmp_path: Path, *, title: str = "ASR Stub") -> Meeting:
    project = Project.objects.create(name=f"ASR Project {title}")
    meeting = Meeting.objects.create(
        project=project,
        title=title,
        sample_id=f"asr_stub_{title}",
        pipeline_metadata={"enable_diarization": True},
    )
    meeting_dir = tmp_path / "meetings" / str(meeting.id)
    meeting_dir.mkdir(parents=True)
    audio_path = meeting_dir / "audio.wav"
    audio_path.write_bytes(b"RIFF....WAVEfmt ")  # tiny placeholder bytes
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


@pytest.mark.django_db
def test_run_asr_happy_path(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Happy ASR")
    result = run_asr_for_meeting(
        meeting,
        enable_diarization=True,
        transcribe_file=_mock_transcribe(_pipeline_payload()),
    )

    meeting.refresh_from_db()
    assert result.meeting_id == str(meeting.id)
    assert result.import_result.segments_created >= 1
    assert result.import_result.turns_created >= 1
    assert TranscriptSegment.objects.filter(meeting=meeting).exists()
    assert meeting.transcript_json_path.endswith("audio.json")
    assert Path(meeting.transcript_json_path).is_file()
    assert Path(meeting.audio_file_path).is_file()
    assert meeting.asr_model == "mock-whisper"
    assert meeting.duration_s == 1.5
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    assert result.metadata.diarization_status == "ok"
    assert result.metadata.force is False


@pytest.mark.django_db
def test_run_asr_diarization_soft_fail(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Soft Fail ASR")
    payload = _pipeline_payload(
        diarization={"mode": "offline", "status": "failed", "error": "boom"},
    )
    result = run_asr_for_meeting(
        meeting,
        enable_diarization=True,
        transcribe_file=_mock_transcribe(payload),
    )

    meeting.refresh_from_db()
    assert result.metadata.diarization_status == "failed"
    assert TranscriptSegment.objects.filter(meeting=meeting).exists()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING


@pytest.mark.django_db
def test_run_asr_missing_audio_path() -> None:
    project = Project.objects.create(name="Missing Audio Project")
    meeting = Meeting.objects.create(
        project=project,
        title="No Audio",
        sample_id="no_audio",
    )
    with pytest.raises(AsrExecutorError, match="no audio_file_path"):
        run_asr_for_meeting(meeting, transcribe_file=_mock_transcribe(_pipeline_payload()))


@pytest.mark.django_db
def test_run_asr_missing_audio_file(tmp_path: Path) -> None:
    project = Project.objects.create(name="Missing File Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Missing File",
        sample_id="missing_file",
        audio_file_path=str(tmp_path / "does-not-exist.wav"),
    )
    with pytest.raises(AsrExecutorError, match="Audio file not found"):
        run_asr_for_meeting(meeting, transcribe_file=_mock_transcribe(_pipeline_payload()))


@pytest.mark.django_db
def test_run_asr_ml_import_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    meeting = _make_stub_meeting(tmp_path, title="ML Missing")

    def _boom(*_args, **_kwargs):
        raise ImportError("No module named 'mlx_whisper'")

    monkeypatch.setattr(
        "apps.meetings.asr_executor._import_audio_transcriber",
        _boom,
    )
    with pytest.raises(AsrExecutorError, match="ML dependencies missing"):
        run_asr_for_meeting(meeting)


@pytest.mark.django_db
def test_run_asr_injectable_import_error(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Injectable ImportError")

    def _boom(*_args, **_kwargs):
        raise ImportError("mlx missing")

    with pytest.raises(AsrExecutorError, match="ML dependencies missing"):
        run_asr_for_meeting(meeting, transcribe_file=_boom)


@pytest.mark.django_db
def test_run_asr_auto_force_on_reimport_with_mentions(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Force ReASR")
    run_asr_for_meeting(
        meeting,
        transcribe_file=_mock_transcribe(_pipeline_payload()),
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )

    second = run_asr_for_meeting(
        meeting,
        transcribe_file=_mock_transcribe(_pipeline_payload(model="mock-whisper-2")),
    )
    assert second.metadata.force is True
    meeting.refresh_from_db()
    assert meeting.asr_model == "mock-whisper-2"
    mention = EntityMention.objects.filter(meeting=meeting).first()
    assert mention is not None
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.REJECTED


@pytest.mark.django_db
def test_run_asr_force_false_blocked_with_mentions(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Blocked ReASR")
    run_asr_for_meeting(
        meeting,
        transcribe_file=_mock_transcribe(_pipeline_payload()),
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )

    with pytest.raises(AsrExecutorError, match="re-import would detach"):
        run_asr_for_meeting(
            meeting,
            force=False,
            transcribe_file=_mock_transcribe(_pipeline_payload()),
        )


@pytest.mark.django_db
def test_runner_wires_default_executor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Runner Wire")
    job, created = create_queued_asr_job_for_meeting(meeting)
    assert created is True
    assert job.status == AsrRunJob.Status.QUEUED

    calls: list[object] = []

    def _fake_executor(m, *, enable_diarization=True, **_kwargs):
        calls.append((m.id, enable_diarization))
        return run_asr_for_meeting(
            m,
            enable_diarization=enable_diarization,
            transcribe_file=_mock_transcribe(_pipeline_payload()),
        )

    monkeypatch.setattr(
        "apps.meetings.asr_job_runner.run_asr_for_meeting",
        _fake_executor,
    )
    batch = process_queued_asr_jobs(limit=1, meeting=meeting)
    assert batch.claimed == 1
    assert batch.succeeded == 1
    assert batch.failed == 0
    job.refresh_from_db()
    assert job.status == AsrRunJob.Status.SUCCEEDED
    assert job.metadata.get("asr_model") == "mock-whisper"
    assert job.metadata.get("diarization_status") == "ok"
    assert calls and calls[0][0] == meeting.id


@pytest.mark.django_db
def test_runner_marks_failed_on_executor_error(
    tmp_path: Path,
) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Runner Fail")
    job, _ = create_queued_asr_job_for_meeting(meeting)
    job.mark_running()

    def _boom(*_args, **_kwargs):
        raise AsrExecutorError("Audio file not found for meeting.")

    ok, job = execute_claimed_asr_job(job, executor=_boom)
    assert ok is False
    assert job.status == AsrRunJob.Status.FAILED
    assert job.error_code == "AsrExecutorError"
    assert "Audio file not found" in job.error_message
    assert job.metadata.get("stage") == "executor"
    # ASR failure must not invent NER error plane.
    assert not MeetingAnalysisState.objects.filter(meeting=meeting).exists()


@pytest.mark.django_db
def test_process_queued_asr_jobs_queued_to_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Queued Fail")
    job, created = create_queued_asr_job_for_meeting(meeting)
    assert created is True
    assert job.status == AsrRunJob.Status.QUEUED

    def _boom(*_args, **_kwargs):
        raise AsrExecutorError(
            "Failed reading /home/user/secret/audio.wav"
        )

    monkeypatch.setattr(
        "apps.meetings.asr_job_runner.run_asr_for_meeting",
        _boom,
    )
    batch = process_queued_asr_jobs(limit=1, meeting=meeting)
    assert batch.claimed == 1
    assert batch.succeeded == 0
    assert batch.failed == 1

    job.refresh_from_db()
    assert job.status == AsrRunJob.Status.FAILED
    assert job.status != AsrRunJob.Status.RUNNING
    assert job.error_code == "AsrExecutorError"
    assert "/Users/" not in job.error_message
    assert "[path]" in job.error_message
    assert "audio.wav" in job.metadata.get("raw_error_message", "")
    assert not MeetingAnalysisState.objects.filter(meeting=meeting).exists()


def _capture_transcribe(payload: dict):
    captured: dict = {}

    def _transcribe(audio_path, output_dir=None, **kwargs):
        captured.update(kwargs)
        return _mock_transcribe(payload)(audio_path, output_dir, **kwargs)

    return captured, _transcribe


@pytest.mark.django_db
def test_new_meeting_asr_uses_train_mode(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="New Train ASR")
    captured, transcribe = _capture_transcribe(_pipeline_payload())
    result = run_asr_for_meeting(meeting, transcribe_file=transcribe)
    assert captured["enable_diarization"] is True
    assert captured["diarization_mode"] == "train"
    assert captured.get("diarization_run_id") in (None, "")
    assert result.metadata.diarization_mode == "train"


@pytest.mark.django_db
def test_infer_rerun_uses_same_meeting_run(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Rerun Infer ASR")
    run_asr_for_meeting(
        meeting,
        transcribe_file=_mock_transcribe(_pipeline_payload()),
    )
    captured, transcribe = _capture_transcribe(_pipeline_payload())
    result = run_asr_for_meeting(
        meeting,
        diarization_mode="infer",
        transcribe_file=transcribe,
    )
    assert captured["diarization_mode"] == "infer"
    assert captured["diarization_run_id"] == "mock-diar-1"
    assert result.metadata.diarization_run_id == "mock-diar-1"


@pytest.mark.django_db
def test_infer_without_saved_run_is_rejected(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Infer Without Run")
    with pytest.raises(AsrExecutorError, match="explicit MLflow run_id"):
        run_asr_for_meeting(
            meeting,
            diarization_mode="infer",
            transcribe_file=_mock_transcribe(_pipeline_payload()),
        )


@pytest.mark.django_db
def test_foreign_meeting_run_is_rejected(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Purchase ASR")
    run_asr_for_meeting(
        meeting,
        transcribe_file=_mock_transcribe(_pipeline_payload()),
    )
    other = _make_stub_meeting(tmp_path, title="GenBI ASR")
    DiarizationRun.objects.create(
        meeting=other,
        mlflow_run_id="genbi-perfect-confidence",
        mode="train",
        speaker_count=2,
        metrics={"gmm_confidence_mean": 1.0},
        params={"status": "ok"},
    )
    with pytest.raises(AsrExecutorError, match="does not belong"):
        run_asr_for_meeting(
            meeting,
            diarization_mode="infer",
            diarization_run_id="genbi-perfect-confidence",
            transcribe_file=_mock_transcribe(_pipeline_payload()),
        )


@pytest.mark.django_db
def test_foreign_perfect_confidence_does_not_change_new_meeting_train(
    tmp_path: Path,
) -> None:
    other = _make_stub_meeting(tmp_path, title="GenBI Perfect")
    DiarizationRun.objects.create(
        meeting=other,
        mlflow_run_id="genbi-perfect-confidence",
        mode="train",
        speaker_count=2,
        metrics={"gmm_confidence_mean": 1.0},
        params={"status": "ok"},
    )
    target = _make_stub_meeting(tmp_path, title="Purchase Fresh")
    captured, transcribe = _capture_transcribe(_pipeline_payload())
    run_asr_for_meeting(target, transcribe_file=transcribe)
    assert captured["diarization_mode"] == "train"
    assert captured.get("diarization_run_id") in (None, "")


@pytest.mark.django_db
def test_retrain_passes_previous_speaker_count(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Retrain Count")
    run_asr_for_meeting(
        meeting,
        transcribe_file=_mock_transcribe(
            _pipeline_payload(
                diarization={
                    "run_id": "purchase-run",
                    "status": "ok",
                    "speaker_count": 7,
                }
            )
        ),
    )
    captured, transcribe = _capture_transcribe(_pipeline_payload())
    run_asr_for_meeting(meeting, transcribe_file=transcribe)
    assert captured["diarization_mode"] == "train"
    assert captured["previous_speaker_count"] == 7


@pytest.mark.django_db
def test_failed_run_is_not_used_for_infer(tmp_path: Path) -> None:
    meeting = _make_stub_meeting(tmp_path, title="Failed Run Infer")
    DiarizationRun.objects.create(
        meeting=meeting,
        mlflow_run_id="failed-run",
        mode="train",
        speaker_count=2,
        params={"status": "failed"},
        training_metadata={"status": "failed"},
    )
    with pytest.raises(AsrExecutorError, match="explicit MLflow run_id"):
        run_asr_for_meeting(
            meeting,
            diarization_mode="infer",
            transcribe_file=_mock_transcribe(_pipeline_payload()),
        )
    with pytest.raises(AsrExecutorError, match="does not belong"):
        run_asr_for_meeting(
            meeting,
            diarization_mode="infer",
            diarization_run_id="failed-run",
            transcribe_file=_mock_transcribe(_pipeline_payload()),
        )
