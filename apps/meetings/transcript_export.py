"""Export speaker turns (post-ASR transcript) as JSONL/CSV/TXT."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from io import StringIO

from django.utils.translation import gettext as _

from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting

TRANSCRIPT_EXPORT_FORMATS = {"jsonl", "csv", "txt"}

_CSV_FIELDS = (
    "sample_id",
    "turn_id",
    "speaker",
    "start_time",
    "end_time",
    "text",
    "confidence",
)


def _speaker_label(meeting_speaker) -> str:
    if meeting_speaker is None:
        return _("Unknown speaker")
    if meeting_speaker.speaker_id and meeting_speaker.speaker:
        label = meeting_speaker.speaker.display_name
    else:
        label = meeting_speaker.local_label
    return (label or "").strip() or _("Unknown speaker")


def _format_hhmmss(total_seconds: float | int | None) -> str:
    try:
        seconds = max(0, int(round(float(total_seconds or 0))))
    except (TypeError, ValueError):
        seconds = 0
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def speaker_turn_export_rows(meeting: Meeting) -> list[dict]:
    turns = (
        SpeakerTurn.objects.filter(meeting=meeting)
        .select_related("meeting_speaker", "meeting_speaker__speaker")
        .order_by("start_s", "source_turn_id")
    )
    sample_id = meeting.sample_id or str(meeting.id)
    rows: list[dict] = []
    for turn in turns:
        rows.append(
            {
                "sample_id": sample_id,
                "turn_id": turn.source_turn_id,
                "speaker": _speaker_label(turn.meeting_speaker),
                "start_time": turn.start_s,
                "end_time": turn.end_s,
                "text": turn.text,
                "confidence": float(turn.confidence)
                if turn.confidence is not None
                else None,
            }
        )
    return rows


def _render_transcript_txt(rows: list[dict]) -> str:
    if not rows:
        return ""
    lines: list[str] = []
    current_speaker: str | None = None
    for row in rows:
        speaker = str(row.get("speaker") or "").strip() or _("Unknown speaker")
        if speaker != current_speaker:
            if lines:
                lines.append("")
            lines.append(f"{speaker}:")
            current_speaker = speaker
        timestamp = _format_hhmmss(row.get("start_time"))
        text = str(row.get("text") or "").strip()
        lines.append(f"[{timestamp}] {text}")
    return "\n".join(lines) + "\n"


def render_transcript_export(rows: Iterable[dict], export_format: str) -> str:
    if export_format not in TRANSCRIPT_EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format: {export_format}")

    rows = list(rows)
    if export_format == "jsonl":
        return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if export_format == "txt":
        return _render_transcript_txt(rows)

    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(_CSV_FIELDS))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()
