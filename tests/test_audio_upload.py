"""Meeting stub creation from uploads, including ffmpeg audio extraction."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile

from apps.meetings.audio_upload import (
    AudioUploadError,
    _extract_audio_track,
    create_meeting_stub_from_audio,
)
from apps.meetings.models import Meeting
from apps.projects.models import Project

_TINY_WAV = (
    b"RIFF$\x00\x00\x00WAVEfmt "
    b"\x10\x00\x00\x00\x01\x00\x01\x00"
    b"D\xac\x00\x00\x88X\x01\x00"
    b"\x02\x00\x10\x00data\x00\x00\x00\x00"
)


@pytest.fixture
def project(db) -> Project:
    return Project.objects.create(name="Upload Project")


def test_extract_audio_track_invokes_ffmpeg(tmp_path, monkeypatch) -> None:
    source = tmp_path / "in.mp4"
    dest = tmp_path / "out.wav"
    source.write_bytes(b"fake-mp4")

    seen: dict[str, list[str]] = {}

    def fake_run(cmd, **_kwargs):
        seen["cmd"] = list(cmd)
        Path(cmd[-1]).write_bytes(_TINY_WAV)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(
        "apps.meetings.audio_upload._ffmpeg_executable", lambda: "/usr/bin/ffmpeg"
    )
    monkeypatch.setattr("apps.meetings.audio_upload.subprocess.run", fake_run)

    _extract_audio_track(source, dest)

    assert dest.read_bytes() == _TINY_WAV
    assert seen["cmd"][0] == "/usr/bin/ffmpeg"
    assert "-i" in seen["cmd"]
    assert str(source) in seen["cmd"]
    assert "0:a:0" in seen["cmd"]


def test_extract_audio_track_raises_when_ffmpeg_fails(tmp_path, monkeypatch) -> None:
    source = tmp_path / "in.mkv"
    dest = tmp_path / "out.wav"
    source.write_bytes(b"fake-mkv")

    def fake_run(cmd, **_kwargs):
        return subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="Output file does not contain any stream\n"
        )

    monkeypatch.setattr(
        "apps.meetings.audio_upload._ffmpeg_executable", lambda: "/usr/bin/ffmpeg"
    )
    monkeypatch.setattr("apps.meetings.audio_upload.subprocess.run", fake_run)

    with pytest.raises(AudioUploadError, match="Could not extract an audio track"):
        _extract_audio_track(source, dest)
    assert not dest.exists()


@pytest.mark.django_db
def test_native_wav_is_stored_without_ffmpeg(
    settings, tmp_path, project, monkeypatch
) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"

    def boom(*_args, **_kwargs):
        raise AssertionError("ffmpeg must not run for native audio")

    monkeypatch.setattr("apps.meetings.audio_upload._extract_audio_track", boom)

    meeting = create_meeting_stub_from_audio(
        project=project,
        title="Native Wav",
        uploaded_file=SimpleUploadedFile(
            "sample.wav", _TINY_WAV, content_type="audio/wav"
        ),
    )
    audio_path = Path(meeting.audio_file_path)
    assert audio_path.name == "audio.wav"
    assert audio_path.read_bytes() == _TINY_WAV
    assert meeting.pipeline_metadata.get("extracted_audio") is not True
    assert meeting.pipeline_metadata.get("source_filename") == "sample.wav"


@pytest.mark.django_db
def test_container_upload_extracts_and_drops_source(
    settings, tmp_path, project, monkeypatch
) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"

    def fake_extract(source_path, dest_path) -> None:
        assert source_path.suffix == ".mov"
        dest_path.write_bytes(_TINY_WAV)

    monkeypatch.setattr(
        "apps.meetings.audio_upload._extract_audio_track", fake_extract
    )

    meeting = create_meeting_stub_from_audio(
        project=project,
        title="Legacy MOV",
        uploaded_file=SimpleUploadedFile(
            "ОтецИоанн.MOV",
            b"fake-mov",
            content_type="video/quicktime",
        ),
    )
    audio_path = Path(meeting.audio_file_path)
    assert audio_path.name == "audio.wav"
    assert audio_path.read_bytes() == _TINY_WAV
    assert meeting.pipeline_metadata.get("extracted_audio") is True
    assert meeting.pipeline_metadata.get("source_filename") == "ОтецИоанн.MOV"
    assert list(audio_path.parent.glob("source*")) == []


@pytest.mark.django_db
def test_extract_failure_deletes_meeting_stub(
    settings, tmp_path, project, monkeypatch
) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"

    def boom(_source_path, _dest_path) -> None:
        raise AudioUploadError("Could not extract an audio track from this file.")

    monkeypatch.setattr("apps.meetings.audio_upload._extract_audio_track", boom)

    with pytest.raises(AudioUploadError, match="Could not extract"):
        create_meeting_stub_from_audio(
            project=project,
            title="Broken",
            uploaded_file=SimpleUploadedFile(
                "clip.mp4", b"x", content_type="video/mp4"
            ),
        )
    assert Meeting.objects.count() == 0
    media = Path(settings.MEDIA_ROOT) / "meetings"
    if media.exists():
        assert list(media.iterdir()) == []
