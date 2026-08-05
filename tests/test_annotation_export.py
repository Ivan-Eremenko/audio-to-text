"""Tests for transcript segment export used by annotation tools."""

from __future__ import annotations

from src.contracts.transcript import MeetingTranscript, TranscriptSegment
from src.datasets.annotation_export import (
    transcript_segments_for_annotation,
    transcript_turns_for_annotation,
)
from src.datasets.sample_loader import LoadedSample, SampleMetadata, load_sample
from tests.fixture_paths import SAMPLE_ID, SAMPLES_DIR, TRANSCRIPT_ID


def _loaded_sample(transcript: MeetingTranscript) -> LoadedSample:
    return LoadedSample(
        metadata=SampleMetadata(sample_id="demo", file="demo.json"),
        transcript=transcript,
    )


def test_transcript_segments_for_annotation_contains_required_fields() -> None:
    transcript = MeetingTranscript(
        transcript_id="demo",
        duration_sec=20.0,
        segments=[
            TranscriptSegment(
                segment_id="0",
                text="План бюджета интегрируется в систему",
                start_time=0.0,
                end_time=5.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="   ",
                start_time=5.0,
                end_time=6.0,
            ),
        ],
    )
    rows = transcript_segments_for_annotation(_loaded_sample(transcript))
    assert len(rows) == 1
    row = rows[0]
    assert row["sample_id"] == "demo"
    assert row["transcript_id"] == "demo"
    assert row["segment_id"] == "0"
    assert row["speaker_label"] == "Speaker_1"
    assert row["start_time"] == 0.0
    assert row["end_time"] == 5.0
    assert "План бюджета" in row["text"]
    assert row["text_preview"]


def test_transcript_segments_for_annotation_skips_empty_text() -> None:
    transcript = MeetingTranscript(
        transcript_id="demo",
        duration_sec=10.0,
        segments=[
            TranscriptSegment(
                segment_id="0",
                text="",
                start_time=0.0,
                end_time=5.0,
            ),
            TranscriptSegment(
                segment_id="1",
                text="требование к отчету",
                start_time=5.0,
                end_time=10.0,
            ),
        ],
    )
    rows = transcript_segments_for_annotation(_loaded_sample(transcript), min_text_chars=1)
    assert len(rows) == 1
    assert rows[0]["segment_id"] == "1"


def test_demo_meeting_export_has_rows() -> None:
    loaded = load_sample(SAMPLE_ID, samples_dir=SAMPLES_DIR)
    rows = transcript_segments_for_annotation(loaded)
    assert len(rows) > 0
    assert rows[0]["sample_id"] == SAMPLE_ID
    assert rows[0]["transcript_id"] == TRANSCRIPT_ID


def test_transcript_turns_for_annotation_contains_required_fields() -> None:
    transcript = MeetingTranscript(
        transcript_id="demo",
        duration_sec=20.0,
        segments=[
            TranscriptSegment(
                segment_id="0",
                text="План бюджета",
                start_time=0.0,
                end_time=5.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="интегрируется в систему",
                start_time=5.0,
                end_time=10.0,
                speaker_label="Speaker_1",
            ),
        ],
    )
    rows = transcript_turns_for_annotation(_loaded_sample(transcript))
    assert len(rows) == 1
    row = rows[0]
    assert row["turn_id"] == "turn_demo_0000"
    assert row["segment_ids"] == ["0", "1"]
    assert row["segment_count"] == 2
    assert "План бюджета" in row["text"]
    assert row["text_preview"]


def test_demo_meeting_turn_export_has_fewer_rows_than_segments() -> None:
    loaded = load_sample(SAMPLE_ID, samples_dir=SAMPLES_DIR)
    segment_rows = transcript_segments_for_annotation(loaded)
    turn_rows = transcript_turns_for_annotation(loaded)
    assert len(turn_rows) > 0
    assert len(turn_rows) < len(segment_rows)
