"""Deterministic validation for fake NER extraction output."""

from __future__ import annotations

from src.contracts.entities import ChunkExtractionResult, ValidationIssue, ValidationReport
from src.contracts.transcript import MeetingTranscript


def validate_chunk_extraction(
    result: ChunkExtractionResult,
    *,
    transcript: MeetingTranscript,
) -> ValidationReport:
    """Validate chunk extraction against source transcript segments."""
    segments_by_id = {segment.segment_id: segment for segment in transcript.segments}
    issues: list[ValidationIssue] = []

    for segment_id in result.transcript_segment_ids:
        if segment_id not in segments_by_id:
            issues.append(
                ValidationIssue(
                    issue_type="unknown_segment",
                    message=f"segment_id {segment_id!r} not in transcript",
                    segment_id=segment_id,
                )
            )

    for index, candidate in enumerate(result.entities):
        segment = segments_by_id.get(candidate.segment_id)
        if segment is None:
            issues.append(
                ValidationIssue(
                    issue_type="unknown_segment",
                    message=f"candidate references missing segment {candidate.segment_id!r}",
                    segment_id=candidate.segment_id,
                    candidate_index=index,
                )
            )
            continue

        if not candidate.mention_text or not candidate.mention_text.strip():
            issues.append(
                ValidationIssue(
                    issue_type="empty_mention",
                    message="mention_text must be non-empty",
                    segment_id=candidate.segment_id,
                    candidate_index=index,
                )
            )
            continue

        if candidate.mention_text.lower() not in segment.text.lower():
            issues.append(
                ValidationIssue(
                    issue_type="mention_not_in_segment",
                    message="mention_text not found in source segment text",
                    segment_id=candidate.segment_id,
                    candidate_index=index,
                )
            )

        if not 0.0 <= candidate.confidence <= 1.0:
            issues.append(
                ValidationIssue(
                    issue_type="invalid_confidence",
                    message="confidence must be between 0 and 1",
                    segment_id=candidate.segment_id,
                    candidate_index=index,
                )
            )

        if candidate.start_time is not None and candidate.start_time < segment.start_time - 1.0:
            issues.append(
                ValidationIssue(
                    issue_type="time_bounds",
                    message="start_time is before segment start",
                    segment_id=candidate.segment_id,
                    candidate_index=index,
                )
            )
        if candidate.end_time is not None and candidate.end_time > segment.end_time + 1.0:
            issues.append(
                ValidationIssue(
                    issue_type="time_bounds",
                    message="end_time is after segment end",
                    segment_id=candidate.segment_id,
                    candidate_index=index,
                )
            )

    return ValidationReport(valid=len(issues) == 0, issues=issues)
