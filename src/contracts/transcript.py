"""Canonical transcript contract aligned with ASR + diarization pipeline output."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

# ASR/diarization segment times can drift slightly from container duration (chunking, rounding).
DEFAULT_DURATION_TOLERANCE_SEC = 1.0


class SourceSegmentMapping(BaseModel):
    """Maps a derived segment back to its source chunk/segment in the pipeline."""

    source_chunk_id: str | None = None
    source_segment_id: str | None = None
    original_start_time: float | None = None
    original_end_time: float | None = None


class DiarizationInfo(BaseModel):
    """Metadata for a diarization run attached to a meeting transcript."""

    diarization_run_id: str | None = None
    model_name: str | None = None
    clustering_method: str | None = None
    speaker_count: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SpeakerTurnSegmentRef(BaseModel):
    """Maps a source transcript segment into joined speaker-turn text."""

    segment_id: str
    position: int
    start_time: float
    end_time: float
    text_start_char: int
    text_end_char: int


class SpeakerTurn(BaseModel):
    """Aggregated speaker utterance (Telemost-style) or gold-annotation turn unit."""

    speaker_label: str | None = None
    start_time: float
    end_time: float
    confidence: float | None = None
    turn_id: str | None = None
    text: str | None = None
    segments: list[SpeakerTurnSegmentRef] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_turn(self) -> SpeakerTurn:
        if self.end_time < self.start_time:
            raise ValueError("speaker turn end_time must be >= start_time")

        if not self.segments:
            return self

        positions = [segment.position for segment in self.segments]
        if len(positions) != len(set(positions)):
            raise ValueError("speaker turn segment position values must be unique")
        if positions != sorted(positions):
            raise ValueError("speaker turn segment positions must be ordered")

        text_len = len(self.text or "")
        for segment in self.segments:
            if not (0 <= segment.text_start_char <= segment.text_end_char <= text_len):
                raise ValueError(
                    f"invalid char offsets for segment {segment.segment_id!r} in turn text"
                )
        return self


class TranscriptSegment(BaseModel):
    """Atomic transcript fragment with timestamps and optional speaker assignment."""

    segment_id: str
    text: str
    start_time: float
    end_time: float
    speaker_label: str | None = None
    speaker_turn: SpeakerTurn | None = None
    source_mapping: SourceSegmentMapping | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_times(self) -> TranscriptSegment:
        if self.end_time < self.start_time:
            raise ValueError(
                f"segment {self.segment_id}: end_time must be >= start_time"
            )
        return self


class MeetingTranscript(BaseModel):
    """Canonical meeting-level transcript used by web import and NER agents."""

    transcript_id: str
    meeting_id: str | None = None
    language: str | None = None
    duration_sec: float | None = None
    diarization: DiarizationInfo | None = None
    segments: list[TranscriptSegment]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("segments")
    @classmethod
    def segments_must_not_be_empty(cls, value: list[TranscriptSegment]) -> list[TranscriptSegment]:
        if not value:
            raise ValueError("segments must contain at least one item")
        return value

    @model_validator(mode="after")
    def validate_segment_ids_and_duration(self) -> MeetingTranscript:
        segment_ids = [segment.segment_id for segment in self.segments]
        if len(segment_ids) != len(set(segment_ids)):
            raise ValueError("segment_id values must be unique within MeetingTranscript")

        if self.duration_sec is not None:
            tolerance = DEFAULT_DURATION_TOLERANCE_SEC
            for segment in self.segments:
                if segment.start_time < -tolerance:
                    raise ValueError(
                        f"segment {segment.segment_id}: start_time is before transcript start"
                    )
                if segment.end_time > self.duration_sec + tolerance:
                    raise ValueError(
                        f"segment {segment.segment_id}: end_time exceeds duration_sec"
                    )
        return self

    @classmethod
    def from_pipeline_output(cls, payload: dict[str, Any]) -> MeetingTranscript:
        """Normalize raw JSON from ``AudioTranscriber.transcribe_file()`` / saved output."""
        audio_file = payload.get("audio_file", "unknown")
        transcript_id = Path(str(audio_file)).stem

        segments: list[TranscriptSegment] = []
        for raw in payload.get("segments", []):
            segment_metadata = {
                key: raw[key]
                for key in (
                    "prob",
                    "speaker_second",
                    "prob_second",
                    "was_hdbscan_noise",
                )
                if key in raw
            }
            segments.append(
                TranscriptSegment(
                    segment_id=str(raw["id"]),
                    text=raw.get("text", ""),
                    start_time=float(raw["start"]),
                    end_time=float(raw["end"]),
                    speaker_label=raw.get("speaker"),
                    metadata=segment_metadata,
                )
            )

        diarization_block = payload.get("diarization")
        diarization: DiarizationInfo | None = None
        if isinstance(diarization_block, dict):
            diarization_metadata = {
                key: value
                for key, value in diarization_block.items()
                if key not in {"run_id", "speaker_count"}
            }
            diarization = DiarizationInfo(
                diarization_run_id=diarization_block.get("run_id"),
                model_name=payload.get("model"),
                clustering_method="umap_hdbscan_gmm",
                speaker_count=diarization_block.get("speaker_count"),
                metadata=diarization_metadata,
            )

        return cls(
            transcript_id=transcript_id,
            language=payload.get("language"),
            duration_sec=payload.get("duration_s"),
            diarization=diarization,
            segments=segments,
            metadata={
                key: payload[key]
                for key in (
                    "audio_file",
                    "model",
                    "transcription_time_s",
                    "rtf",
                )
                if key in payload
            },
        )
