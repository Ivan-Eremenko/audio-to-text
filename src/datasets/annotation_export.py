"""Helpers to export transcript segments for manual annotation UIs."""

from __future__ import annotations

from typing import Any

from src.datasets.sample_loader import LoadedSample
from src.datasets.turns import TurnBuildConfig, build_speaker_turns

TEXT_PREVIEW_MAX_CHARS = 120


def _text_preview(text: str, max_chars: int = TEXT_PREVIEW_MAX_CHARS) -> str:
    stripped = text.strip()
    if len(stripped) <= max_chars:
        return stripped
    return stripped[: max_chars - 1].rstrip() + "…"


def transcript_segments_for_annotation(
    loaded_sample: LoadedSample,
    *,
    min_text_chars: int = 1,
) -> list[dict[str, Any]]:
    """Convert a loaded sample into flat rows suitable for annotation tools."""
    rows: list[dict[str, Any]] = []
    for segment in loaded_sample.transcript.segments:
        if len(segment.text.strip()) < min_text_chars:
            continue
        rows.append(
            {
                "sample_id": loaded_sample.metadata.sample_id,
                "transcript_id": loaded_sample.transcript.transcript_id,
                "segment_id": segment.segment_id,
                "speaker_label": segment.speaker_label,
                "start_time": segment.start_time,
                "end_time": segment.end_time,
                "text": segment.text,
                "text_preview": _text_preview(segment.text),
            }
        )
    return rows


def transcript_turns_for_annotation(
    loaded_sample: LoadedSample,
    *,
    config: TurnBuildConfig | None = None,
    min_text_chars: int = 1,
) -> list[dict[str, Any]]:
    """Convert a loaded sample into speaker-turn rows for annotation tools."""
    turns = build_speaker_turns(
        loaded_sample.transcript,
        sample_id=loaded_sample.metadata.sample_id,
        config=config,
    )
    rows: list[dict[str, Any]] = []
    for turn in turns:
        text = turn.text or ""
        if len(text.strip()) < min_text_chars:
            continue
        segment_ids = [segment.segment_id for segment in turn.segments]
        rows.append(
            {
                "sample_id": loaded_sample.metadata.sample_id,
                "transcript_id": loaded_sample.transcript.transcript_id,
                "turn_id": turn.turn_id,
                "speaker_label": turn.speaker_label,
                "start_time": turn.start_time,
                "end_time": turn.end_time,
                "duration_sec": turn.end_time - turn.start_time,
                "segment_ids": segment_ids,
                "segment_count": len(segment_ids),
                "text": text,
                "text_preview": _text_preview(text),
            }
        )
    return rows
