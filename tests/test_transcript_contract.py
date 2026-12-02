"""Tests for canonical transcript contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.contracts.transcript import (
    DEFAULT_DURATION_TOLERANCE_SEC,
    DiarizationInfo,
    MeetingTranscript,
    TranscriptSegment,
)

SAMPLES_DIR = Path("datasets/samples")

# Extend this list when new pipeline JSON samples are added under datasets/samples/.
PIPELINE_SAMPLE_PATHS = [
    SAMPLES_DIR / "Purchase_meeting.json",
    SAMPLES_DIR / "GenBI_020426.json",
]


@pytest.mark.parametrize(
    "sample_path",
    PIPELINE_SAMPLE_PATHS,
    ids=[path.stem for path in PIPELINE_SAMPLE_PATHS],
)
def test_pipeline_sample_validates_from_pipeline_output(sample_path: Path) -> None:
    if not sample_path.exists():
        pytest.skip(f"Sample transcript not found: {sample_path}")

    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    transcript = MeetingTranscript.from_pipeline_output(payload)

    assert transcript.transcript_id == sample_path.stem
    assert transcript.duration_sec == pytest.approx(payload["duration_s"])
    assert len(transcript.segments) > 0
    assert transcript.segments[0].speaker_label is not None
    assert transcript.diarization is not None
    assert transcript.diarization.diarization_run_id is not None
    assert transcript.diarization.speaker_count is not None


def test_purchase_meeting_sample_speaker_count() -> None:
    sample_path = SAMPLES_DIR / "Purchase_meeting.json"
    if not sample_path.exists():
        pytest.skip(f"Sample transcript not found: {sample_path}")

    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    transcript = MeetingTranscript.from_pipeline_output(payload)
    assert transcript.diarization is not None
    assert transcript.diarization.speaker_count == 7
    assert 6 <= transcript.diarization.speaker_count <= 10
    assert transcript.diarization.speaker_count != 2


def test_minimal_synthetic_meeting_transcript_validates() -> None:
    transcript = MeetingTranscript(
        transcript_id="demo",
        language="ru",
        duration_sec=10.0,
        segments=[
            TranscriptSegment(
                segment_id="seg-1",
                text="пример",
                start_time=0.0,
                end_time=2.5,
                speaker_label="Speaker_1",
            )
        ],
        diarization=DiarizationInfo(
            diarization_run_id="run-demo",
            speaker_count=1,
            metadata={"mode": "infer"},
        ),
    )
    assert transcript.transcript_id == "demo"
    assert transcript.diarization is not None
    assert transcript.diarization.metadata["mode"] == "infer"


def test_duplicate_segment_id_fails() -> None:
    with pytest.raises(ValidationError, match="unique"):
        MeetingTranscript(
            transcript_id="dup",
            duration_sec=30.0,
            segments=[
                TranscriptSegment(
                    segment_id="same",
                    text="a",
                    start_time=0.0,
                    end_time=1.0,
                ),
                TranscriptSegment(
                    segment_id="same",
                    text="b",
                    start_time=1.0,
                    end_time=2.0,
                ),
            ],
        )


def test_segment_end_before_start_fails() -> None:
    with pytest.raises(ValidationError, match="end_time"):
        TranscriptSegment(
            segment_id="bad",
            text="oops",
            start_time=5.0,
            end_time=4.0,
        )


def test_segment_outside_duration_fails() -> None:
    with pytest.raises(ValidationError, match="duration_sec"):
        MeetingTranscript(
            transcript_id="bounds",
            duration_sec=10.0,
            segments=[
                TranscriptSegment(
                    segment_id="seg-1",
                    text="late",
                    start_time=0.0,
                    end_time=12.0,
                )
            ],
        )


def test_segment_within_duration_tolerance_passes() -> None:
    duration = 10.0
    MeetingTranscript(
        transcript_id="tolerance",
        duration_sec=duration,
        segments=[
            TranscriptSegment(
                segment_id="seg-1",
                text="edge",
                start_time=0.0,
                end_time=duration + DEFAULT_DURATION_TOLERANCE_SEC * 0.5,
            )
        ],
    )


def test_segment_beyond_duration_tolerance_fails() -> None:
    duration = 10.0
    with pytest.raises(ValidationError, match="duration_sec"):
        MeetingTranscript(
            transcript_id="tolerance_exceeded",
            duration_sec=duration,
            segments=[
                TranscriptSegment(
                    segment_id="seg-1",
                    text="too late",
                    start_time=0.0,
                    end_time=duration + DEFAULT_DURATION_TOLERANCE_SEC + 0.01,
                )
            ],
        )
