"""Fail-closed validation of MeetingSummary map/reduce LLM output."""

from __future__ import annotations

from dataclasses import dataclass, field
from uuid import UUID

from src.contracts.meeting_context import (
    MeetingContextChunk,
    MeetingContextDocument,
    MeetingContextSourceRef,
    MeetingContextTurn,
    MeetingContextWorkstream,
    count_sentences,
)


@dataclass(frozen=True)
class ValidateIssue:
    code: str
    message: str
    chunk_id: str | None = None


@dataclass
class ValidatedMeetingContextResult:
    ok: bool
    document: MeetingContextDocument | None = None
    chunks: list[MeetingContextChunk] = field(default_factory=list)
    issues: list[ValidateIssue] = field(default_factory=list)


def _unknown_ids(found: list[UUID], allowed: set[UUID]) -> list[UUID]:
    return [item for item in found if item not in allowed]


def validate_meeting_context_chunk(
    *,
    chunk_id: str,
    request_turns: list[MeetingContextTurn],
    response: MeetingContextChunk,
) -> tuple[MeetingContextChunk | None, list[ValidateIssue]]:
    issues: list[ValidateIssue] = []
    allowed = {turn.turn_id for turn in request_turns}
    unknown = _unknown_ids(response.source_turn_ids, allowed)
    if unknown:
        issues.append(
            ValidateIssue(
                code="unknown_turn_id",
                message=f"chunk {chunk_id} cites unknown turn ids: {unknown}",
                chunk_id=chunk_id,
            )
        )
    for workstream in response.workstreams:
        extra = _unknown_ids(workstream.source_turn_ids, allowed)
        if extra:
            issues.append(
                ValidateIssue(
                    code="unknown_turn_id",
                    message=f"workstream {workstream.name!r} cites unknown turn ids",
                    chunk_id=chunk_id,
                )
            )
    if not response.purpose_fragments and not response.workstreams:
        issues.append(
            ValidateIssue(
                code="empty_chunk_theme",
                message=f"chunk {chunk_id} has empty purpose_fragments and workstreams",
                chunk_id=chunk_id,
            )
        )
    if issues:
        return None, issues
    request_ids = [turn.turn_id for turn in request_turns]
    source_ids = response.source_turn_ids or request_ids
    workstreams = [
        workstream
        if workstream.source_turn_ids
        else workstream.model_copy(update={"source_turn_ids": list(source_ids)})
        for workstream in response.workstreams
    ]
    return (
        response.model_copy(
            update={
                "chunk_id": chunk_id,
                "source_turn_ids": source_ids,
                "workstreams": workstreams,
            }
        ),
        [],
    )


def _fill_source_refs(
    document: MeetingContextDocument,
    allowed: set[UUID],
    excerpt_by_id: dict[UUID, str],
) -> MeetingContextDocument:
    ids = list(dict.fromkeys([*document.source_turn_ids, *[ref.ref_id for ref in document.source_refs]]))
    ids = [item for item in ids if item in allowed]
    refs = [
        MeetingContextSourceRef(
            kind="speaker_turn",
            ref_id=turn_id,
            excerpt=excerpt_by_id.get(turn_id, "")[:600],
        )
        for turn_id in ids
    ]
    return document.model_copy(update={"source_turn_ids": ids, "source_refs": refs})


def validate_meeting_context_document(
    *,
    chunks: list[MeetingContextChunk],
    response: MeetingContextDocument,
    allowed_turn_ids: set[UUID],
    excerpt_by_id: dict[UUID, str],
) -> ValidatedMeetingContextResult:
    issues: list[ValidateIssue] = []
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        issues.append(ValidateIssue(code="duplicate_chunk_id", message="duplicate map chunk_id"))
    allowed_from_chunks = set()
    for chunk in chunks:
        allowed_from_chunks.update(chunk.source_turn_ids)
    allowed = set(allowed_turn_ids) & (allowed_from_chunks or set(allowed_turn_ids))

    unknown = _unknown_ids(response.source_turn_ids, allowed)
    if unknown:
        issues.append(
            ValidateIssue(
                code="unknown_turn_id",
                message=f"reduce cites unknown turn ids: {unknown}",
            )
        )
    for workstream in response.workstreams:
        extra = _unknown_ids(workstream.source_turn_ids, allowed)
        if extra:
            issues.append(
                ValidateIssue(
                    code="unknown_turn_id",
                    message=f"workstream {workstream.name!r} cites unknown turn ids",
                )
            )
    if not response.purpose.strip() and not response.workstreams:
        issues.append(
            ValidateIssue(
                code="empty_purpose_workstreams",
                message="purpose and workstreams cannot both be empty",
            )
        )
    sentences = count_sentences(response.summary_text)
    if sentences < 2 or sentences > 4:
        issues.append(
            ValidateIssue(
                code="summary_sentence_bounds",
                message=f"summary_text must have 2–4 sentences, got {sentences}",
            )
        )
    if issues:
        return ValidatedMeetingContextResult(ok=False, chunks=chunks, issues=issues)

    filled = _fill_source_refs(response, allowed, excerpt_by_id)
    if not filled.source_turn_ids and allowed:
        # Reduce no longer emits UUIDs; provenance is reconstructed from map
        # chunks / export. Empty LLM citations must not fail the job.
        filled = _fill_source_refs(
            response.model_copy(update={"source_turn_ids": list(allowed)}),
            allowed,
            excerpt_by_id,
        )
    if not filled.source_turn_ids:
        return ValidatedMeetingContextResult(
            ok=False,
            chunks=chunks,
            issues=[
                ValidateIssue(
                    code="missing_source_turns",
                    message="validated document has no source_turn_ids",
                )
            ],
        )
    workstreams = [
        workstream
        if workstream.source_turn_ids
        else workstream.model_copy(update={"source_turn_ids": list(filled.source_turn_ids)})
        for workstream in filled.workstreams
    ]
    if workstreams != list(filled.workstreams):
        filled = filled.model_copy(update={"workstreams": workstreams})
    return ValidatedMeetingContextResult(ok=True, document=filled, chunks=chunks)


def workstreams_as_dicts(workstreams: list[MeetingContextWorkstream]) -> list[dict]:
    return [item.model_dump(mode="json") for item in workstreams]
