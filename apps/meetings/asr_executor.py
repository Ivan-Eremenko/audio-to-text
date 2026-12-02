"""DB-to-importer ASR executor for uploaded meeting audio.

Lazy-imports ``AudioTranscriber`` so a web-only env can load Django apps;
ML dependency failures surface only when execute is called.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from apps.diarization.models import TranscriptSegment
from apps.meetings.diarization_plan import resolve_meeting_diarization_plan
from apps.meetings.importers import (
    TranscriptImportError,
    TranscriptImportResult,
    TranscriptReimportBlockedError,
    import_transcript_into_meeting,
)
from apps.meetings.models import Meeting
from src.contracts.transcript import MeetingTranscript
from src.transcriber.diarization_policy import DiarizationPolicyError

_ML_DEPS_MESSAGE = (
    "ML dependencies missing. Install full requirements.txt "
    "(mlx_whisper stack) to run ASR."
)


class AsrExecutorError(Exception):
    """Domain error while preparing or executing ASR for a meeting."""


@dataclass(frozen=True)
class AsrExecutorMetadata:
    audio_file_path: str
    transcript_json_path: str
    asr_model: str
    duration_s: float | None
    transcription_time_s: float | None
    rtf: float | None
    enable_diarization: bool
    diarization_status: str | None
    diarization_mode: str | None
    diarization_run_id: str | None
    force: bool


@dataclass(frozen=True)
class AsrExecutorResult:
    meeting_id: str
    import_result: TranscriptImportResult
    metadata: AsrExecutorMetadata


def _resolve_force(meeting: Meeting, force: bool | None) -> bool:
    if force is not None:
        return force
    return TranscriptSegment.objects.filter(meeting=meeting).exists()


def _resolve_enable_diarization(
    meeting: Meeting,
    enable_diarization: bool | None,
) -> bool:
    if enable_diarization is not None:
        return bool(enable_diarization)
    meta = meeting.pipeline_metadata or {}
    return bool(meta.get("enable_diarization", True))


def _diarization_status_from_payload(
    payload: dict[str, Any],
    *,
    enable_diarization: bool,
) -> str | None:
    if not enable_diarization:
        return None
    block = payload.get("diarization")
    if not isinstance(block, dict):
        return "ok"
    status = block.get("status")
    if status == "failed":
        return "failed"
    return str(status) if status else "ok"


def _import_audio_transcriber() -> type:
    try:
        from src.transcriber.processor import AudioTranscriber
    except ImportError as exc:
        raise AsrExecutorError(_ML_DEPS_MESSAGE) from exc
    return AudioTranscriber


def _ensure_json_artifact(
    payload: dict[str, Any],
    *,
    json_path: Path,
) -> None:
    if json_path.is_file():
        return
    try:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
    except OSError as exc:
        raise AsrExecutorError(
            f"Failed to write transcript JSON: {exc}"
        ) from exc
    if not json_path.is_file():
        raise AsrExecutorError(
            f"Transcript JSON was not created at {json_path}."
        )


def run_asr_for_meeting(
    meeting: Meeting,
    *,
    enable_diarization: bool | None = None,
    force: bool | None = None,
    diarization_mode: str | None = None,
    diarization_run_id: str | None = None,
    transcribe_file: Callable[..., dict[str, Any]] | None = None,
) -> AsrExecutorResult:
    """
    Run ASR (+ optional diarization) for a meeting and import into its graph.

    Job lifecycle is owned by ``asr_job_runner``; this function only produces
    transcript artifacts and shared-import side effects.
    """
    audio_raw = (meeting.audio_file_path or "").strip()
    if not audio_raw:
        raise AsrExecutorError(
            "Meeting has no audio_file_path; upload audio before running ASR."
        )
    audio_path = Path(audio_raw)
    if not audio_path.is_file():
        raise AsrExecutorError(
            f"Audio file not found for meeting {meeting.id}."
        )

    resolved_force = _resolve_force(meeting, force)
    resolved_diarization = _resolve_enable_diarization(meeting, enable_diarization)
    try:
        plan = resolve_meeting_diarization_plan(
            meeting,
            enable_diarization=resolved_diarization,
            requested_mode=diarization_mode,
            requested_run_id=diarization_run_id,
        )
    except DiarizationPolicyError as exc:
        raise AsrExecutorError(str(exc)) from exc
    output_dir = audio_path.parent
    json_path = output_dir / f"{audio_path.stem}.json"

    try:
        if transcribe_file is None:
            AudioTranscriber = _import_audio_transcriber()
            transcriber = AudioTranscriber(
                enable_diarization=plan.enabled,
                diarization_mode=plan.mode,
                diarization_run_id=plan.run_id,
                diarization_meeting_id=plan.meeting_id,
                previous_speaker_count=plan.previous_speaker_count,
            )
            payload = transcriber.transcribe_file(
                audio_path,
                output_dir=output_dir,
            )
        else:
            payload = transcribe_file(
                audio_path,
                output_dir=output_dir,
                enable_diarization=plan.enabled,
                diarization_mode=plan.mode,
                diarization_run_id=plan.run_id,
                diarization_meeting_id=plan.meeting_id,
                previous_speaker_count=plan.previous_speaker_count,
            )
    except ImportError as exc:
        raise AsrExecutorError(_ML_DEPS_MESSAGE) from exc
    except AsrExecutorError:
        raise
    except Exception as exc:  # noqa: BLE001 - domain-wrap hard ASR failures
        raise AsrExecutorError(f"ASR transcription failed: {exc}") from exc

    if not isinstance(payload, dict):
        raise AsrExecutorError("ASR transcription returned an invalid payload.")

    # Prefer absolute audio path so importer does not store basename-only.
    payload = dict(payload)
    payload["audio_file"] = str(audio_path.resolve())

    _ensure_json_artifact(payload, json_path=json_path)
    json_resolved = str(json_path.resolve())

    try:
        transcript = MeetingTranscript.from_pipeline_output(payload)
    except Exception as exc:  # noqa: BLE001 - contract/normalize failures
        raise AsrExecutorError(
            f"Failed to normalize ASR output: {exc}"
        ) from exc

    try:
        import_result = import_transcript_into_meeting(
            meeting,
            transcript,
            source_path=json_resolved,
            force=resolved_force,
        )
    except (TranscriptReimportBlockedError, TranscriptImportError) as exc:
        raise AsrExecutorError(str(exc)) from exc

    meeting.refresh_from_db()
    update_fields: list[str] = []
    if meeting.transcript_json_path != json_resolved:
        meeting.transcript_json_path = json_resolved
        update_fields.append("transcript_json_path")
    absolute_audio = str(audio_path.resolve())
    if meeting.audio_file_path != absolute_audio:
        meeting.audio_file_path = absolute_audio
        update_fields.append("audio_file_path")
    asr_model = str(payload.get("model") or meeting.asr_model or "")
    if asr_model and meeting.asr_model != asr_model:
        meeting.asr_model = asr_model
        update_fields.append("asr_model")
    duration = payload.get("duration_s")
    if duration is not None and meeting.duration_s != duration:
        meeting.duration_s = float(duration)
        update_fields.append("duration_s")
    if update_fields:
        meeting.save(update_fields=update_fields)

    metadata = AsrExecutorMetadata(
        audio_file_path=absolute_audio,
        transcript_json_path=json_resolved,
        asr_model=asr_model,
        duration_s=float(duration) if duration is not None else meeting.duration_s,
        transcription_time_s=(
            float(payload["transcription_time_s"])
            if payload.get("transcription_time_s") is not None
            else None
        ),
        rtf=float(payload["rtf"]) if payload.get("rtf") is not None else None,
        enable_diarization=resolved_diarization,
        diarization_status=_diarization_status_from_payload(
            payload,
            enable_diarization=resolved_diarization,
        ),
        diarization_mode=plan.mode,
        diarization_run_id=plan.run_id,
        force=resolved_force,
    )
    return AsrExecutorResult(
        meeting_id=str(meeting.id),
        import_result=import_result,
        metadata=metadata,
    )
