"""Canonical data contracts for transcripts and NER structured output."""

from src.contracts.entities import (
    ChunkExtractionResult,
    EntityCategory,
    EntityExtractionCheck,
    EntityMentionCandidate,
    ValidationIssue,
    ValidationReport,
)
from src.contracts.perplexity_normalize import (
    EntityNormalizeBatch,
    EntityNormalizeEnvelope,
    EntityNormalizeItem,
    compute_name_corrected,
    entity_normalize_batch_json_schema,
    names_equal,
    seed_normalize_item,
)
from src.contracts.transcript import (
    DiarizationInfo,
    MeetingTranscript,
    SourceSegmentMapping,
    SpeakerTurn,
    SpeakerTurnSegmentRef,
    TranscriptSegment,
)

__all__ = [
    "ChunkExtractionResult",
    "DiarizationInfo",
    "EntityCategory",
    "EntityExtractionCheck",
    "EntityMentionCandidate",
    "EntityNormalizeBatch",
    "EntityNormalizeEnvelope",
    "EntityNormalizeItem",
    "MeetingTranscript",
    "SourceSegmentMapping",
    "SpeakerTurn",
    "SpeakerTurnSegmentRef",
    "TranscriptSegment",
    "ValidationIssue",
    "ValidationReport",
    "compute_name_corrected",
    "entity_normalize_batch_json_schema",
    "names_equal",
    "seed_normalize_item",
]
