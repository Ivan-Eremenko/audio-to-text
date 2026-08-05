"""Deterministic segment selection for fake NER runs."""

from __future__ import annotations

from src.contracts.transcript import MeetingTranscript, TranscriptSegment


def select_non_empty_segments(
    transcript: MeetingTranscript,
    *,
    limit: int = 3,
) -> list[TranscriptSegment]:
    """Return up to ``limit`` segments with non-empty text, in transcript order."""
    if limit < 1:
        raise ValueError("limit must be >= 1")

    selected: list[TranscriptSegment] = []
    for segment in transcript.segments:
        if not segment.text or not segment.text.strip():
            continue
        selected.append(segment)
        if len(selected) >= limit:
            break
    return selected
