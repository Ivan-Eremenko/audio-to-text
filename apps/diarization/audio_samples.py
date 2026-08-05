"""Select and serve short speaker audio samples for the Speakers Evidence UI."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from apps.diarization.models import SpeakerAudioSample, TranscriptSegment
from apps.meetings.models import Meeting, MeetingSpeaker

SAMPLES_PER_SPEAKER = 2
MIN_DURATION_S = 2.0
MAX_DURATION_S = 8.0
IDEAL_DURATION_S = 5.0


def _segment_duration(segment: TranscriptSegment) -> float:
    return float(segment.end_s) - float(segment.start_s)


def _rank_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Prefer 2–8s clips; rank by confidence then duration (or closeness to ideal)."""
    valid = [s for s in segments if _segment_duration(s) > 0]
    if not valid:
        return []

    preferred = [
        s
        for s in valid
        if MIN_DURATION_S <= _segment_duration(s) <= MAX_DURATION_S
    ]
    if preferred:

        def preferred_key(segment: TranscriptSegment) -> tuple[float, float]:
            prob = float(segment.prob) if segment.prob is not None else -1.0
            return (-prob, -_segment_duration(segment))

        return sorted(preferred, key=preferred_key)

    def fallback_key(segment: TranscriptSegment) -> tuple[float, float]:
        prob = float(segment.prob) if segment.prob is not None else -1.0
        return (abs(_segment_duration(segment) - IDEAL_DURATION_S), -prob)

    return sorted(valid, key=fallback_key)


def _samples_for_speaker(meeting_speaker: MeetingSpeaker) -> list[SpeakerAudioSample]:
    segments = list(
        TranscriptSegment.objects.filter(meeting_speaker=meeting_speaker)
    )
    ranked = _rank_segments(segments)[:SAMPLES_PER_SPEAKER]
    return [
        SpeakerAudioSample(
            meeting_speaker=meeting_speaker,
            start_s=segment.start_s,
            end_s=segment.end_s,
            audio_path="",
            is_centroid_example=(index == 0),
        )
        for index, segment in enumerate(ranked)
    ]


def replace_audio_samples(meeting: Meeting) -> int:
    """Delete existing samples for the meeting and recreate from transcript segments."""
    SpeakerAudioSample.objects.filter(meeting_speaker__meeting=meeting).delete()
    samples: list[SpeakerAudioSample] = []
    for meeting_speaker in MeetingSpeaker.objects.filter(meeting=meeting):
        samples.extend(_samples_for_speaker(meeting_speaker))
    if samples:
        SpeakerAudioSample.objects.bulk_create(samples)
    return len(samples)


def ensure_audio_samples(meeting: Meeting) -> int:
    """
    Idempotent backfill: create samples only for speakers that have none yet.
    Returns the number of newly created sample rows.
    """
    speakers_with_samples = set(
        SpeakerAudioSample.objects.filter(meeting_speaker__meeting=meeting)
        .values_list("meeting_speaker_id", flat=True)
        .distinct()
    )
    samples: list[SpeakerAudioSample] = []
    for meeting_speaker in MeetingSpeaker.objects.filter(meeting=meeting):
        if meeting_speaker.id in speakers_with_samples:
            continue
        samples.extend(_samples_for_speaker(meeting_speaker))
    if samples:
        SpeakerAudioSample.objects.bulk_create(samples)
    return len(samples)


def _slice_wav_file(audio_path: Path, *, start_s: float, end_s: float) -> bytes:
    """Slice a PCM WAV; non-16-bit sources go through pydub for browser-safe PCM."""
    import wave

    with wave.open(str(audio_path), "rb") as src:
        rate = src.getframerate()
        channels = src.getnchannels()
        sample_width = src.getsampwidth()
        n_frames = src.getnframes()
        start_frame = max(0, int(float(start_s) * rate))
        end_frame = min(n_frames, int(float(end_s) * rate))
        if end_frame <= start_frame:
            raise ValueError("invalid audio sample window")
        if sample_width != 2:
            # Float/24-bit WAV often silent in <audio>; normalize via pydub.
            return _slice_with_pydub(audio_path, start_s=start_s, end_s=end_s)
        src.setpos(start_frame)
        frames = src.readframes(end_frame - start_frame)

    buffer = BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(sample_width)
        out.setframerate(rate)
        out.writeframes(frames)
    return buffer.getvalue()


def _slice_with_pydub(audio_path: Path, *, start_s: float, end_s: float) -> bytes:
    from pydub import AudioSegment

    audio = AudioSegment.from_file(str(audio_path))
    start_ms = max(0, int(float(start_s) * 1000))
    end_ms = min(len(audio), int(float(end_s) * 1000))
    if end_ms <= start_ms:
        raise ValueError("invalid audio sample window")
    # 16-bit PCM WAV — Safari/Chrome play this reliably; float32 WAV often silent.
    clip = audio[start_ms:end_ms].set_sample_width(2)
    buffer = BytesIO()
    clip.export(buffer, format="wav")
    return buffer.getvalue()


def resolve_meeting_audio_path(meeting: Meeting) -> Path | None:
    """
    Resolve Meeting.audio_file_path to an existing file.

    Transcript imports often store only a basename (e.g. ``SocPharma_090626.webm``)
    while the file lives under ``data/audio/`` or MEDIA. Absolute uploaded paths
    are returned as-is when present.
    """
    raw = (meeting.audio_file_path or "").strip()
    if not raw:
        return None

    direct = Path(raw)
    if direct.is_file():
        return direct.resolve()

    from django.conf import settings

    bases: list[Path] = [
        Path(settings.BASE_DIR),
        Path(settings.MEDIA_ROOT),
        Path(settings.BASE_DIR) / "data" / "audio",
        Path(settings.MEDIA_ROOT) / "meetings" / str(meeting.id),
    ]
    transcript_json = (getattr(meeting, "transcript_json_path", None) or "").strip()
    if transcript_json:
        bases.append(Path(transcript_json).parent)

    candidates: list[Path] = []
    for base in bases:
        if not direct.is_absolute():
            candidates.append(base / direct)
        candidates.append(base / direct.name)

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_file():
            return candidate.resolve()
    return None


def meeting_audio_is_playable(meeting: Meeting) -> bool:
    """True when meeting audio can be resolved to an existing file on disk."""
    return resolve_meeting_audio_path(meeting) is not None


def ensure_resolved_meeting_audio_path(meeting: Meeting) -> Path | None:
    """Resolve audio path and persist an absolute path when a basename was stored."""
    resolved = resolve_meeting_audio_path(meeting)
    if resolved is None:
        return None
    absolute = str(resolved)
    if meeting.audio_file_path != absolute:
        meeting.audio_file_path = absolute
        meeting.save(update_fields=["audio_file_path"])
    return resolved


def slice_meeting_audio_clip(
    meeting: Meeting,
    *,
    start_s: float,
    end_s: float,
) -> tuple[bytes, str]:
    """
    Extract [start_s, end_s] from Meeting.audio_file_path as WAV bytes.

    Raises FileNotFoundError if the meeting audio is missing, ValueError if the
    requested window is empty/invalid.
    """
    audio_path = resolve_meeting_audio_path(meeting)
    if audio_path is None:
        raise FileNotFoundError("meeting audio is not available")

    suffix = audio_path.suffix.lower()
    if suffix == ".wav":
        payload = _slice_wav_file(audio_path, start_s=start_s, end_s=end_s)
    else:
        try:
            payload = _slice_with_pydub(audio_path, start_s=start_s, end_s=end_s)
        except ImportError as exc:
            raise FileNotFoundError(
                f"cannot slice {suffix} audio without pydub installed"
            ) from exc
    return payload, "audio/wav"
