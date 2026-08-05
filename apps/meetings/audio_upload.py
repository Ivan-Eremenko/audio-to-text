"""Create Meeting stubs from browser audio uploads (no ASR / NER yet)."""

from __future__ import annotations

import shutil
from pathlib import Path

from django.conf import settings
from django.core.files.uploadedfile import UploadedFile

from apps.meetings.models import Meeting
from apps.meetings.utils import normalize_sample_id
from apps.projects.models import Project

ALLOWED_AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".m4a", ".webm"})


class AudioUploadError(Exception):
    """Domain error while storing an uploaded audio file as a meeting stub."""


def _extension_for_upload(uploaded_file: UploadedFile) -> str:
    name = getattr(uploaded_file, "name", "") or ""
    ext = Path(name).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise AudioUploadError(
            f"Unsupported audio extension {ext or '(none)'}. "
            f"Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}."
        )
    return ext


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

    Does not create MeetingAnalysisState, mark NER pending, or queue AsrRunJob.
    """
    resolved_title = (title or "").strip()
    if not resolved_title:
        raise AudioUploadError("Meeting title is required.")

    ext = _extension_for_upload(uploaded_file)
    canonical_sample_id = normalize_sample_id(sample_id or resolved_title)

    meeting = Meeting.objects.create(
        project=project,
        title=resolved_title,
        sample_id=canonical_sample_id,
        pipeline_metadata={"enable_diarization": bool(enable_diarization)},
    )

    meeting_dir = Path(settings.MEDIA_ROOT) / "meetings" / str(meeting.id)
    dest_path = meeting_dir / f"audio{ext}"

    try:
        meeting_dir.mkdir(parents=True, exist_ok=True)
        with dest_path.open("wb") as handle:
            for chunk in uploaded_file.chunks():
                handle.write(chunk)
        meeting.audio_file_path = str(dest_path.resolve())
        meeting.save(update_fields=["audio_file_path"])
    except Exception as exc:
        meeting.delete()
        if meeting_dir.exists():
            shutil.rmtree(meeting_dir, ignore_errors=True)
        raise AudioUploadError(f"Failed to store audio file: {exc}") from exc

    return meeting
