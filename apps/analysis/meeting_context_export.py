"""Export chronological SpeakerTurns for MeetingSummary LLM generation."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from apps.analysis.entity_summary_export import _load_meeting_turns, _speaker_label
from src.contracts.meeting_context import (
    CHUNK_MAX_CHARS,
    CHUNK_MAX_TURNS,
    TURN_TEXT_MAX,
    MeetingContextTurn,
    hash_transcript_input,
)


@dataclass(frozen=True)
class MeetingContextExport:
    meeting_id: UUID
    project_id: UUID | None
    turns: list[MeetingContextTurn]
    chunks: list[list[MeetingContextTurn]]
    transcript_input_hash: str
    allowed_turn_ids: frozenset[UUID]


def _as_context_turn(turn) -> MeetingContextTurn:
    return MeetingContextTurn(
        turn_id=turn.id,
        source_turn_id=(turn.source_turn_id or "").strip(),
        speaker_label=_speaker_label(turn.meeting_speaker),
        text=(turn.text or "").strip()[:TURN_TEXT_MAX],
        start_s=turn.start_s,
        meeting_speaker_id=turn.meeting_speaker_id,
    )


def chunk_context_turns(
    turns: list[MeetingContextTurn],
    *,
    max_turns: int = CHUNK_MAX_TURNS,
    max_chars: int = CHUNK_MAX_CHARS,
) -> list[list[MeetingContextTurn]]:
    if max_turns < 1:
        raise ValueError("max_turns must be >= 1")
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if not turns:
        return []
    chunks: list[list[MeetingContextTurn]] = []
    current: list[MeetingContextTurn] = []
    current_chars = 0
    for turn in turns:
        text_len = len(turn.text or "")
        would_exceed = current and (
            len(current) >= max_turns or (current_chars + text_len) > max_chars
        )
        if would_exceed:
            chunks.append(current)
            current = []
            current_chars = 0
        current.append(turn)
        current_chars += text_len
    if current:
        chunks.append(current)
    return chunks


def transcript_hash_for_turns(turns: list[MeetingContextTurn]) -> str:
    return hash_transcript_input(
        [
            (turn.turn_id, turn.text, turn.meeting_speaker_id, turn.start_s)
            for turn in turns
        ]
    )


def export_meeting_context(
    meeting,
    *,
    max_turns: int = CHUNK_MAX_TURNS,
    max_chars: int = CHUNK_MAX_CHARS,
) -> MeetingContextExport:
    raw_turns = _load_meeting_turns(meeting)
    turns = [_as_context_turn(turn) for turn in raw_turns]
    return MeetingContextExport(
        meeting_id=meeting.id,
        project_id=getattr(meeting, "project_id", None),
        turns=turns,
        chunks=chunk_context_turns(turns, max_turns=max_turns, max_chars=max_chars),
        transcript_input_hash=transcript_hash_for_turns(turns),
        allowed_turn_ids=frozenset(turn.turn_id for turn in turns),
    )
