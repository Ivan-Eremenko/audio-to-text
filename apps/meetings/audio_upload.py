"""Create Meeting stubs from browser audio uploads (no ASR / NER yet).

Native audio is stored as-is. Video/container uploads have the first audio
track extracted with ffmpeg (via imageio-ffmpeg) into a WAV for ASR/playback.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from django.conf import settings
from django.core.files.uploadedfile import UploadedFile
from django.utils.translation import gettext as _

from apps.meetings.models import Meeting
from apps.meetings.utils import normalize_sample_id
from apps.projects.models import Project

# Stored without conversion — Whisper/librosa and browser playback already handle these.
NATIVE_AUDIO_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".oga", ".flac", ".aac", ".opus"}
)
# Containers that may include a video stream; extract the audio track first.
EXTRACTABLE_MEDIA_EXTENSIONS = frozenset(
    {".mp4", ".mov", ".mkv", ".avi", ".m4v", ".mpeg", ".mpg", ".3gp", ".wmv"}
)
ALLOWED_AUDIO_EXTENSIONS = NATIVE_AUDIO_EXTENSIONS | EXTRACTABLE_MEDIA_EXTENSIONS

EXTRACTED_AUDIO_NAME = "audio.wav"
FFMPEG_TIMEOUT_S = 600


class AudioUploadError(Exception):
    """Domain error while storing an uploaded audio file as a meeting stub."""


def allowed_extensions_label() -> str:
    return ", ".join(sorted(ALLOWED_AUDIO_EXTENSIONS))


def _extension_for_upload(uploaded_file: UploadedFile) -> str:
    name = getattr(uploaded_file, "name", "") or ""
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise AudioUploadError(
            _("Unsupported audio extension {ext}. Allowed: {allowed}.").format(
                ext=ext or "(none)",
                allowed=allowed_extensions_label(),
            )
        )
    return ext


def _ffmpeg_executable() -> str:
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise AudioUploadError(
            _("ffmpeg is required to extract audio from video files. "
              "Install imageio-ffmpeg from requirements.txt.")
        ) from exc
    try:
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise AudioUploadError(
            "Could not locate an ffmpeg binary to extract the audio track."
        ) from exc


def _extract_audio_track(source_path: Path, dest_path: Path) -> None:
    """Demux the first audio stream from a container into 16-bit PCM WAV."""
    ffmpeg = _ffmpeg_executable()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source_path),
        "-vn",
        "-map",
        "0:a:0",
        "-acodec",
        "pcm_s16le",
        "-ac",
        "1",
        str(dest_path),
    ]
    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        dest_path.unlink(missing_ok=True)
        raise AudioUploadError(
            _("Timed out extracting the audio track. "
              "Try a shorter file or convert to .wav / .mp3 first.")
        ) from exc
    except OSError as exc:
        dest_path.unlink(missing_ok=True)
        raise AudioUploadError(_("Failed to run ffmpeg: {exc}").format(exc=exc)) from exc

    if (
        completed.returncode != 0
        or not dest_path.is_file()
        or dest_path.stat().st_size <= 0
    ):
        dest_path.unlink(missing_ok=True)
        detail = (completed.stderr or completed.stdout or "").strip()
        message = _("Could not extract an audio track from this file.")
        if detail:
            last_line = detail.splitlines()[-1].strip()
            message = f"{message} {last_line[:300]}"
        raise AudioUploadError(message)


def _write_upload(uploaded_file: UploadedFile, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("wb") as handle:
        for chunk in uploaded_file.chunks():
            handle.write(chunk)


def create_meeting_stub_from_audio(
    *,
    project: Project,
    title: str,
    uploaded_file: UploadedFile,
    sample_id: str | None = None,
    enable_diarization: bool = True,
) -> Meeting:
    """
    Create a Meeting stub and store the audio under MEDIA_ROOT.

    Video/container uploads are demuxed to ``audio.wav`` first. Does not create
    MeetingAnalysisState, mark NER pending, or queue AsrRunJob.
    """
    resolved_title = (title or "").strip()
    if not resolved_title:
        raise AudioUploadError(_("Meeting title is required."))

    ext = _extension_for_upload(uploaded_file)
    source_filename = Path(getattr(uploaded_file, "name", "") or "").name
    canonical_sample_id = normalize_sample_id(sample_id or resolved_title)
    extracted = ext in EXTRACTABLE_MEDIA_EXTENSIONS

    meeting = Meeting.objects.create(
        project=project,
        title=resolved_title,
        sample_id=canonical_sample_id,
        pipeline_metadata={"enable_diarization": bool(enable_diarization)},
    )

    meeting_dir = Path(settings.MEDIA_ROOT) / "meetings" / str(meeting.id)
    source_path = meeting_dir / f"source{ext}"

    try:
        _write_upload(uploaded_file, source_path)
        if extracted:
            dest_path = meeting_dir / EXTRACTED_AUDIO_NAME
            _extract_audio_track(source_path, dest_path)
            source_path.unlink(missing_ok=True)
        else:
            dest_path = meeting_dir / f"audio{ext}"
            source_path.replace(dest_path)

        metadata = dict(meeting.pipeline_metadata or {})
        if source_filename:
            metadata["source_filename"] = source_filename
        if extracted:
            metadata["extracted_audio"] = True
        meeting.pipeline_metadata = metadata
        meeting.audio_file_path = str(dest_path.resolve())
        meeting.save(update_fields=["audio_file_path", "pipeline_metadata"])
    except Exception as exc:
        meeting.delete()
        if meeting_dir.exists():
            shutil.rmtree(meeting_dir, ignore_errors=True)
        if isinstance(exc, AudioUploadError):
            raise
        raise AudioUploadError(_("Failed to store audio file: {exc}").format(exc=exc)) from exc

    return meeting
