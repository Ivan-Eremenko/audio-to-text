"""Web audio upload → Meeting stub (Stage 1; no ASR job yet)."""

from __future__ import annotations

from pathlib import Path

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from apps.analysis.models import MeetingAnalysisState
from apps.meetings.models import Meeting
from tests.test_permission_matrix import build_permission_matrix_fixture

# Minimal RIFF/WAVE header + silent payload (not a real recording).
_TINY_WAV = (
    b"RIFF$\x00\x00\x00WAVEfmt "
    b"\x10\x00\x00\x00\x01\x00\x01\x00"
    b"D\xac\x00\x00\x88X\x01\x00"
    b"\x02\x00\x10\x00data\x00\x00\x00\x00"
)


def _upload_url() -> str:
    return reverse("core:upload_meeting")


def _tiny_wav(*, name: str = "sample.wav") -> SimpleUploadedFile:
    return SimpleUploadedFile(name, _TINY_WAV, content_type="audio/wav")


@pytest.mark.django_db
def test_pm_uploads_audio_creates_stub_without_ner_state(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    client.force_login(fixture.users["pm"])

    response = client.post(
        _upload_url(),
        {
            "upload_audio": "1",
            "project": str(fixture.project.id),
            "title": "Kickoff Call",
            "sample_id": "kickoff_audio",
            "enable_diarization": "on",
            "audio": _tiny_wav(),
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.get(sample_id="kickoff_audio")
    assert response.url == reverse("meetings:detail", args=[meeting.id])
    assert meeting.project_id == fixture.project.id
    assert meeting.title == "Kickoff Call"
    assert meeting.pipeline_metadata.get("enable_diarization") is True
    assert meeting.audio_file_path
    audio_path = Path(meeting.audio_file_path)
    assert audio_path.exists()
    assert audio_path.name == "audio.wav"
    assert str(meeting.id) in str(audio_path)
    assert not MeetingAnalysisState.objects.filter(meeting=meeting).exists()


@pytest.mark.django_db
def test_analyst_can_upload_audio(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    client.force_login(fixture.users["analyst"])

    response = client.post(
        _upload_url(),
        {
            "upload_audio": "1",
            "project": str(fixture.project.id),
            "title": "Analyst Audio",
            "audio": _tiny_wav(),
            "enable_diarization": "on",
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.get(title="Analyst Audio")
    assert meeting.project_id == fixture.project.id
    assert Path(meeting.audio_file_path).exists()


@pytest.mark.django_db
def test_viewer_cannot_upload_audio(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    client.force_login(fixture.users["viewer"])

    before = Meeting.objects.count()
    response = client.post(
        _upload_url(),
        {
            "upload_audio": "1",
            "project": str(fixture.project.id),
            "title": "Viewer Audio",
            "audio": _tiny_wav(),
        },
    )
    assert response.status_code == 200
    assert Meeting.objects.count() == before


@pytest.mark.django_db
def test_bad_audio_extension_rejected(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    client.force_login(fixture.users["pm"])

    before = Meeting.objects.count()
    response = client.post(
        _upload_url(),
        {
            "upload_audio": "1",
            "project": str(fixture.project.id),
            "title": "Bad Ext",
            "audio": SimpleUploadedFile(
                "notes.txt",
                b"not audio",
                content_type="text/plain",
            ),
        },
    )
    assert response.status_code == 200
    assert Meeting.objects.count() == before
    assert "Unsupported file type" in response.content.decode()


@pytest.mark.django_db
def test_webm_with_video_webm_content_type_accepted(client, settings, tmp_path) -> None:
    """Browsers commonly report audio-only WebM as video/webm."""
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    client.force_login(fixture.users["pm"])

    response = client.post(
        _upload_url(),
        {
            "upload_audio": "1",
            "project": str(fixture.project.id),
            "title": "WebM Clip",
            "sample_id": "webm_video_ct",
            "enable_diarization": "on",
            "audio": SimpleUploadedFile(
                "clip.webm",
                b"\x1a\x45\xdf\xa3fake-webm",
                content_type="video/webm",
            ),
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.get(sample_id="webm_video_ct")
    assert Path(meeting.audio_file_path).name == "audio.webm"
    assert Path(meeting.audio_file_path).exists()


@pytest.mark.django_db
def test_mp4_upload_extracts_audio_track(
    client, settings, tmp_path, monkeypatch
) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    client.force_login(fixture.users["pm"])

    def fake_extract(source_path, dest_path) -> None:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(_TINY_WAV)

    monkeypatch.setattr(
        "apps.meetings.audio_upload._extract_audio_track", fake_extract
    )

    response = client.post(
        _upload_url(),
        {
            "upload_audio": "1",
            "project": str(fixture.project.id),
            "title": "Zoom Recording",
            "sample_id": "zoom_mp4",
            "enable_diarization": "on",
            "audio": SimpleUploadedFile(
                "call.mp4",
                b"fake-mp4-container",
                content_type="video/mp4",
            ),
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.get(sample_id="zoom_mp4")
    audio_path = Path(meeting.audio_file_path)
    assert audio_path.name == "audio.wav"
    assert audio_path.read_bytes() == _TINY_WAV
    assert meeting.pipeline_metadata.get("extracted_audio") is True
    assert meeting.pipeline_metadata.get("source_filename") == "call.mp4"
    assert not list(audio_path.parent.glob("source*"))


@pytest.mark.django_db
def test_extract_failure_shows_on_audio_field(
    client, settings, tmp_path, monkeypatch
) -> None:
    from apps.meetings.audio_upload import AudioUploadError

    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    client.force_login(fixture.users["pm"])

    def boom(_source_path, _dest_path) -> None:
        raise AudioUploadError("Could not extract an audio track from this file.")

    monkeypatch.setattr("apps.meetings.audio_upload._extract_audio_track", boom)

    before = Meeting.objects.count()
    response = client.post(
        _upload_url(),
        {
            "upload_audio": "1",
            "project": str(fixture.project.id),
            "title": "Silent Video",
            "audio": SimpleUploadedFile(
                "clip.mov",
                b"fake-mov",
                content_type="video/quicktime",
            ),
        },
    )
    assert response.status_code == 200
    assert Meeting.objects.count() == before
    assert "Could not extract an audio track" in response.content.decode()
