"""Parse Yandex Telemost-style transcript TXT into MeetingTranscript."""

from __future__ import annotations

import re
from datetime import date, time
from pathlib import Path

from src.contracts.transcript import (
    DiarizationInfo,
    MeetingTranscript,
    TranscriptSegment,
)

_HEADER_RE = re.compile(
    r"Встреча\s+проходила\s+(\d{2})\.(\d{2})\.(\d{4})\s+с\s+(\d{1,2}):(\d{2})",
    re.IGNORECASE,
)
_TIMESTAMP_RE = re.compile(
    r"^\[(\d{1,2}):(\d{2}):(\d{2})\]\s*(.*)$",
)
_DEFAULT_LAST_SEGMENT_DURATION_SEC = 2.0


class TelemostParseError(Exception):
    """Raised when a Telemost TXT payload cannot be parsed into segments."""


def _parse_timestamp(hours: str, minutes: str, seconds: str) -> float:
    h, m, s = int(hours), int(minutes), int(seconds)
    if m > 59 or s > 59 or h < 0 or m < 0 or s < 0:
        raise TelemostParseError(f"Invalid timestamp [{hours}:{minutes}:{seconds}]")
    return float(h * 3600 + m * 60 + s)


def _is_speaker_line(line: str) -> bool:
    stripped = line.strip()
    return bool(stripped) and stripped.endswith(":") and not stripped.startswith("[")


def parse_telemost_txt(
    text: str,
    *,
    transcript_id: str | None = None,
    source_filename: str | None = None,
) -> MeetingTranscript:
    """
    Convert Telemost-style TXT into a MeetingTranscript.

    Expected shape::

        Встреча проходила DD.MM.YYYY с HH:MM ...

        Speaker Name:
        [00:00:05] utterance text

        Speaker_1:
        [0:00:01] ...
    """
    raw = text if isinstance(text, str) else str(text)
    if raw.startswith("\ufeff"):
        raw = raw.lstrip("\ufeff")

    resolved_id = (transcript_id or "").strip()
    if not resolved_id and source_filename:
        resolved_id = Path(source_filename).stem
    if not resolved_id:
        resolved_id = "telemost_import"

    meeting_date: date | None = None
    meeting_time: time | None = None
    header_match = _HEADER_RE.search(raw)
    if header_match:
        day, month, year, hour, minute = header_match.groups()
        meeting_date = date(int(year), int(month), int(day))
        meeting_time = time(int(hour), int(minute))

    current_speaker: str | None = None
    pending: list[tuple[str, float, str]] = []

    for line_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue

        if _is_speaker_line(stripped):
            current_speaker = stripped[:-1].strip()
            if not current_speaker:
                raise TelemostParseError(
                    f"Empty speaker label on line {line_no}"
                )
            continue

        ts_match = _TIMESTAMP_RE.match(stripped)
        if ts_match:
            if not current_speaker:
                raise TelemostParseError(
                    f"Timestamp on line {line_no} appears before any speaker label"
                )
            hours, minutes, seconds, utterance = ts_match.groups()
            try:
                start = _parse_timestamp(hours, minutes, seconds)
            except TelemostParseError as exc:
                raise TelemostParseError(f"Line {line_no}: {exc}") from exc
            pending.append((current_speaker, start, utterance.strip()))
            continue

        # Ignore free-form header/disclaimer lines that are not speakers/timestamps.

    if not pending:
        raise TelemostParseError(
            "No Telemost segments found. Expected lines like "
            "'Speaker Name:' followed by '[HH:MM:SS] text'."
        )

    segments: list[TranscriptSegment] = []
    for index, (speaker_label, start_time, utterance) in enumerate(pending):
        if index + 1 < len(pending):
            end_time = pending[index + 1][1]
            if end_time < start_time:
                end_time = start_time
        else:
            end_time = start_time + _DEFAULT_LAST_SEGMENT_DURATION_SEC

        segments.append(
            TranscriptSegment(
                segment_id=f"seg_{index + 1:04d}",
                text=utterance,
                start_time=start_time,
                end_time=end_time,
                speaker_label=speaker_label,
            )
        )

    duration_sec = max(segment.end_time for segment in segments)
    speaker_labels = {segment.speaker_label for segment in segments if segment.speaker_label}

    metadata: dict = {
        "source": "telemost_txt",
    }
    if meeting_date is not None:
        metadata["meeting_date"] = meeting_date.isoformat()
    if meeting_time is not None:
        metadata["meeting_time"] = meeting_time.strftime("%H:%M")
    if source_filename:
        metadata["source_filename"] = source_filename

    return MeetingTranscript(
        transcript_id=resolved_id,
        language="ru",
        duration_sec=duration_sec,
        diarization=DiarizationInfo(
            speaker_count=len(speaker_labels),
            metadata={"mode": "telemost_import"},
        ),
        segments=segments,
        metadata=metadata,
    )
