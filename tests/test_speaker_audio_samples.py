"""Speaker audio samples: selection, speakers Evidence UI, and clip endpoint."""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from apps.diarization.audio_samples import (
    ensure_audio_samples,
    ensure_resolved_meeting_audio_path,
    meeting_audio_is_playable,
    replace_audio_samples,
    resolve_meeting_audio_path,
)
from apps.diarization.models import SpeakerAudioSample, TranscriptSegment
from apps.meetings.importers import import_transcript_file
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project, ProjectMembership

SAMPLE_PATH = Path("tests/fixtures/samples/Demo_meeting.json")


def _write_silent_wav(path: Path, *, duration_s: float = 12.0, rate: int = 16000) -> Path:
    """Write a mono 16-bit PCM WAV long enough for sample windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_s * rate)
    with wave.open(str(path), "w") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(struct.pack(f"<{n_frames}h", *([0] * n_frames)))
    return path


def _meeting_with_segments(*, with_audio: Path | None = None) -> tuple[Meeting, MeetingSpeaker]:
    project = Project.objects.create(name="Audio Samples Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Audio Samples Meeting",
        sample_id="audio_samples_meeting",
    )
    if with_audio is not None:
        meeting.audio_file_path = str(with_audio.resolve())
        meeting.save(update_fields=["audio_file_path"])

    speaker = Speaker.objects.create(project=project, display_name="Speaker_1")
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
        speaker=speaker,
    )
    # Prefer mid-length high-confidence segments over short/long ones.
    TranscriptSegment.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_segment_id="seg_short",
        start_s=0.0,
        end_s=0.5,
        text="hi",
        prob=0.99,
    )
    TranscriptSegment.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_segment_id="seg_best",
        start_s=1.0,
        end_s=4.0,
        text="this is a good sample",
        prob=0.95,
    )
    TranscriptSegment.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_segment_id="seg_second",
        start_s=5.0,
        end_s=8.5,
        text="another solid clip",
        prob=0.80,
    )
    TranscriptSegment.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_segment_id="seg_low",
        start_s=9.0,
        end_s=12.0,
        text="lower confidence",
        prob=0.40,
    )
    return meeting, meeting_speaker


@pytest.mark.django_db
def test_replace_audio_samples_picks_top_confident_mid_length() -> None:
    meeting, meeting_speaker = _meeting_with_segments()
    created = replace_audio_samples(meeting)
    assert created == 2

    samples = list(
        SpeakerAudioSample.objects.filter(meeting_speaker=meeting_speaker).order_by(
            "-is_centroid_example",
            "-start_s",
        )
    )
    assert len(samples) == 2
    centroid = next(s for s in samples if s.is_centroid_example)
    other = next(s for s in samples if not s.is_centroid_example)
    assert centroid.start_s == 1.0
    assert centroid.end_s == 4.0
    assert other.start_s == 5.0
    assert other.end_s == 8.5


@pytest.mark.django_db
def test_ensure_audio_samples_is_idempotent() -> None:
    meeting, meeting_speaker = _meeting_with_segments()
    first = ensure_audio_samples(meeting)
    second = ensure_audio_samples(meeting)
    assert first == 2
    assert second == 0
    assert SpeakerAudioSample.objects.filter(meeting_speaker=meeting_speaker).count() == 2


@pytest.mark.django_db
def test_import_transcript_creates_audio_samples() -> None:
    result = import_transcript_file(
        SAMPLE_PATH,
        project_name="Import Samples Project",
    )
    samples = SpeakerAudioSample.objects.filter(meeting_speaker__meeting=result.meeting)
    assert samples.exists()
    assert samples.filter(is_centroid_example=True).exists()


@pytest.mark.django_db
def test_reimport_replaces_audio_sample_windows() -> None:
    result = import_transcript_file(
        SAMPLE_PATH,
        project_name="Reimport Samples Project",
    )
    meeting = result.meeting
    stale = SpeakerAudioSample.objects.filter(meeting_speaker__meeting=meeting).first()
    assert stale is not None
    stale_id = stale.id
    stale.start_s = 999.0
    stale.end_s = 1001.0
    stale.save(update_fields=["start_s", "end_s"])

    import_transcript_file(
        SAMPLE_PATH,
        project_name="Reimport Samples Project",
    )
    assert not SpeakerAudioSample.objects.filter(id=stale_id).exists()
    refreshed = list(
        SpeakerAudioSample.objects.filter(meeting_speaker__meeting=meeting)
    )
    assert refreshed
    assert all(
        not (sample.start_s == 999.0 and sample.end_s == 1001.0)
        for sample in refreshed
    )


@pytest.mark.django_db
def test_speakers_page_shows_samples_and_audio_controls(client, tmp_path) -> None:
    user = get_user_model().objects.create_user(
        email="samples-ui@example.com",
        password="password",
    )
    client.force_login(user)
    audio_path = _write_silent_wav(tmp_path / "meeting.wav")
    meeting, meeting_speaker = _meeting_with_segments(with_audio=audio_path)
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )

    response = client.get(reverse("meetings:speakers", args=[meeting.id]))
    assert response.status_code == 200
    content = response.content.decode()
    assert "No audio samples yet" not in content
    assert "speaker-sample-btn" in content
    assert "data-speaker-sample-play" in content
    assert "· centroid" in content
    sample = SpeakerAudioSample.objects.filter(meeting_speaker=meeting_speaker).first()
    assert sample is not None
    assert (
        f"/meetings/{meeting.id}/speakers/{meeting_speaker.id}/samples/{sample.id}/audio/"
        in content
    )


@pytest.mark.django_db
def test_speakers_page_samples_without_audio_file_skip_player(client) -> None:
    user = get_user_model().objects.create_user(
        email="samples-noaudio@example.com",
        password="password",
    )
    client.force_login(user)
    meeting, meeting_speaker = _meeting_with_segments()
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )

    response = client.get(reverse("meetings:speakers", args=[meeting.id]))
    assert response.status_code == 200
    content = response.content.decode()
    assert "No audio samples yet" not in content
    assert "speaker-sample-btn" not in content
    assert "data-speaker-sample-play" not in content
    assert SpeakerAudioSample.objects.filter(meeting_speaker=meeting_speaker).exists()


@pytest.mark.django_db
def test_resolve_meeting_audio_basename_under_data_audio(settings, tmp_path) -> None:
    settings.BASE_DIR = tmp_path
    audio_path = _write_silent_wav(tmp_path / "data" / "audio" / "legacy.wav")
    meeting, _meeting_speaker = _meeting_with_segments()
    meeting.audio_file_path = "legacy.wav"
    meeting.save(update_fields=["audio_file_path"])

    assert meeting_audio_is_playable(meeting)
    assert resolve_meeting_audio_path(meeting) == audio_path.resolve()

    ensured = ensure_resolved_meeting_audio_path(meeting)
    assert ensured == audio_path.resolve()
    meeting.refresh_from_db()
    assert meeting.audio_file_path == str(audio_path.resolve())


@pytest.mark.django_db
def test_speakers_page_shows_play_buttons_for_basename_audio(
    client, settings, tmp_path
) -> None:
    settings.BASE_DIR = tmp_path
    user = get_user_model().objects.create_user(
        email="samples-basename@example.com",
        password="password",
    )
    client.force_login(user)
    _write_silent_wav(tmp_path / "data" / "audio" / "legacy.wav")
    meeting, meeting_speaker = _meeting_with_segments()
    meeting.audio_file_path = "legacy.wav"
    meeting.save(update_fields=["audio_file_path"])
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )

    response = client.get(reverse("meetings:speakers", args=[meeting.id]))
    assert response.status_code == 200
    content = response.content.decode()
    assert "speaker-sample-btn" in content
    assert "data-speaker-sample-play" in content
    meeting.refresh_from_db()
    assert Path(meeting.audio_file_path).is_file()
    assert SpeakerAudioSample.objects.filter(meeting_speaker=meeting_speaker).exists()


@pytest.mark.django_db
def test_speaker_sample_audio_endpoint_serves_clip(client, tmp_path) -> None:
    user = get_user_model().objects.create_user(
        email="samples-audio@example.com",
        password="password",
    )
    client.force_login(user)
    audio_path = _write_silent_wav(tmp_path / "meeting.wav")
    meeting, meeting_speaker = _meeting_with_segments(with_audio=audio_path)
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )
    replace_audio_samples(meeting)
    sample = SpeakerAudioSample.objects.filter(
        meeting_speaker=meeting_speaker,
        is_centroid_example=True,
    ).get()

    url = reverse(
        "meetings:speaker_sample_audio",
        args=[meeting.id, meeting_speaker.id, sample.id],
    )
    response = client.get(url)
    assert response.status_code == 200
    assert response["Content-Type"] == "audio/wav"
    assert response.content[:4] == b"RIFF"
    from io import BytesIO
    import wave

    with wave.open(BytesIO(response.content), "rb") as wav:
        assert wav.getsampwidth() == 2
        assert wav.getnframes() > 0


@pytest.mark.django_db
def test_speaker_sample_audio_404_without_file(client) -> None:
    user = get_user_model().objects.create_user(
        email="samples-404@example.com",
        password="password",
    )
    client.force_login(user)
    meeting, meeting_speaker = _meeting_with_segments()
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )
    replace_audio_samples(meeting)
    sample = SpeakerAudioSample.objects.filter(meeting_speaker=meeting_speaker).first()
    assert sample is not None

    response = client.get(
        reverse(
            "meetings:speaker_sample_audio",
            args=[meeting.id, meeting_speaker.id, sample.id],
        )
    )
    assert response.status_code == 404


@pytest.mark.django_db
def test_speaker_sample_audio_404_for_foreign_sample(client, tmp_path) -> None:
    user = get_user_model().objects.create_user(
        email="samples-foreign@example.com",
        password="password",
    )
    client.force_login(user)
    audio_path = _write_silent_wav(tmp_path / "meeting.wav")
    meeting_a, speaker_a = _meeting_with_segments(with_audio=audio_path)
    meeting_b, speaker_b = _meeting_with_segments()
    ProjectMembership.objects.get_or_create(
        project=meeting_a.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )
    ProjectMembership.objects.get_or_create(
        project=meeting_b.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )
    replace_audio_samples(meeting_a)
    replace_audio_samples(meeting_b)
    foreign_sample = SpeakerAudioSample.objects.filter(meeting_speaker=speaker_b).first()
    assert foreign_sample is not None

    response = client.get(
        reverse(
            "meetings:speaker_sample_audio",
            args=[meeting_a.id, speaker_a.id, foreign_sample.id],
        )
    )
    assert response.status_code == 404
