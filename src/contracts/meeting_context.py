"""Pydantic contracts for whole-meeting context (MeetingSummary LLM path).

Django-ORM independent. Meeting context is a whole-meeting summary and is
separate from per-entity EntitySummary rows.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Literal, Sequence
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.contracts.entity_summary import EXCERPT_MAX_LENGTH

MEETING_CONTEXT_CONTRACT_VERSION = "meeting-context-contract-v1"
MEETING_CONTEXT_PIPELINE_VERSION = "meeting-context-v1"
MEETING_CONTEXT_PROMPT_VERSION = "meeting-context-prompt-v3"
MEETING_CONTEXT_EMBEDDING_PIPELINE_VERSION = "meeting-context-embedding-v1"
MEETING_CONTEXT_STUB_MODEL_NAME = "deterministic-w4-mvp"
MEETING_CONTEXT_SOURCE_KIND = "speaker_turn"
# Informational coverage threshold for the meeting-context status UI.
DEFAULT_CONTEXT_ELIGIBLE_MIN_RATIO = 0.80

SUMMARY_SENTENCES_MIN = 2
SUMMARY_SENTENCES_MAX = 4
WORKSTREAMS_MAX = 8
OUTCOMES_MAX = 12
CENTRAL_TERMS_MAX = 24
INCIDENTAL_TERMS_MAX = 24
WORKSTREAM_NAME_MAX = 200
WORKSTREAM_DESCRIPTION_MAX = EXCERPT_MAX_LENGTH
OUTCOME_TEXT_MAX = EXCERPT_MAX_LENGTH
TERM_MAX_LENGTH = 120
PURPOSE_MAX_LENGTH = 2000
SUMMARY_TEXT_MAX = 2000
CHUNK_MAX_TURNS = 12
CHUNK_MAX_CHARS = 8000
TURN_TEXT_MAX = EXCERPT_MAX_LENGTH
REDUCE_SOURCE_CHUNKS_MAX = 256

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")

MeetingContextSourceKind = Literal["speaker_turn"]


class StrictModel(BaseModel):
    """Fail-closed: unknown fields are errors."""

    model_config = ConfigDict(extra="forbid")


def count_sentences(text: str) -> int:
    stripped = (text or "").strip()
    if not stripped:
        return 0
    parts = [part.strip() for part in _SENTENCE_SPLIT_RE.split(stripped) if part.strip()]
    return len(parts)


def normalize_context_text(text: str) -> str:
    stripped = text.strip()
    return " ".join(stripped.split())


def sanitize_meeting_context_terms(values: Sequence[str]) -> list[str]:
    """Drop empty and overlong terms. Stored contract stays fail-closed at 120 chars."""
    cleaned: list[str] = []
    for item in values:
        term = str(item).strip()
        if not term or len(term) > TERM_MAX_LENGTH:
            continue
        cleaned.append(term)
    return cleaned


def hash_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_transcript_input(
    turns: Sequence[tuple[UUID | str, str, UUID | str | None, float | None]],
) -> str:
    """SHA-256 over chronological (turn.id, text, speaker_id, start_s)."""
    lines: list[str] = []
    for turn_id, text, speaker_id, start_s in turns:
        speaker_key = str(speaker_id) if speaker_id not in (None, "") else "none"
        start_key = f"{float(start_s):.3f}" if start_s is not None else ""
        lines.append(f"{turn_id}|{speaker_key}|{start_key}|{text}")
    return hash_utf8("\n".join(lines))


def meeting_context_embedding_source_text(
    *,
    purpose: str,
    workstreams: Sequence[dict[str, Any] | Any],
    decisions_or_outcomes: Sequence[str],
) -> str:
    """Deterministic embedding input. Incidental terms and transcript are excluded."""
    parts: list[str] = []
    purpose_text = normalize_context_text(purpose or "")
    if purpose_text:
        parts.append(purpose_text)
    for item in workstreams:
        if isinstance(item, dict):
            name = normalize_context_text(str(item.get("name") or ""))
            description = normalize_context_text(str(item.get("description") or ""))
        else:
            name = normalize_context_text(str(getattr(item, "name", "") or ""))
            description = normalize_context_text(str(getattr(item, "description", "") or ""))
        if name:
            parts.append(name)
        if description:
            parts.append(description)
    for outcome in decisions_or_outcomes:
        text = normalize_context_text(str(outcome or ""))
        if text:
            parts.append(text)
    if not parts:
        raise ValueError("embedding source text is empty")
    return " ".join(parts)


def hash_context_source_text(
    *,
    purpose: str,
    workstreams: Sequence[dict[str, Any] | Any],
    decisions_or_outcomes: Sequence[str],
) -> str:
    return hash_utf8(
        meeting_context_embedding_source_text(
            purpose=purpose,
            workstreams=workstreams,
            decisions_or_outcomes=decisions_or_outcomes,
        )
    )


class MeetingContextTurn(StrictModel):
    """One SpeakerTurn exported for map LLM."""

    turn_id: UUID
    source_turn_id: str = ""
    speaker_label: str = "Unknown speaker"
    text: str = Field(default="", max_length=TURN_TEXT_MAX)
    start_s: float | None = None
    meeting_speaker_id: UUID | None = None

    @field_validator("source_turn_id", "speaker_label", "text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip()


class MeetingContextWorkstream(StrictModel):
    name: str = Field(min_length=1, max_length=WORKSTREAM_NAME_MAX)
    description: str = Field(default="", max_length=WORKSTREAM_DESCRIPTION_MAX)
    source_turn_ids: list[UUID] = Field(default_factory=list)

    @field_validator("name", "description")
    @classmethod
    def _strip_ws(cls, value: str) -> str:
        return value.strip()

    @field_validator("source_turn_ids")
    @classmethod
    def _unique_turn_ids(cls, value: list[UUID]) -> list[UUID]:
        if len(value) != len(set(value)):
            raise ValueError("source_turn_ids must be unique")
        return value


class MeetingContextReduceWorkstream(StrictModel):
    """Reduce-LLM workstream: cite map chunks, never copy turn UUIDs."""

    name: str = Field(min_length=1, max_length=WORKSTREAM_NAME_MAX)
    description: str = Field(default="", max_length=WORKSTREAM_DESCRIPTION_MAX)
    source_chunk_ids: list[str] = Field(default_factory=list, max_length=REDUCE_SOURCE_CHUNKS_MAX)

    @field_validator("name", "description")
    @classmethod
    def _strip_ws(cls, value: str) -> str:
        return value.strip()

    @field_validator("source_chunk_ids")
    @classmethod
    def _unique_chunk_ids(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            chunk_id = str(item).strip()
            if not chunk_id:
                continue
            if len(chunk_id) > 64:
                raise ValueError("source_chunk_id exceeds max length")
            if chunk_id in seen:
                raise ValueError("source_chunk_ids must be unique")
            seen.add(chunk_id)
            cleaned.append(chunk_id)
        return cleaned


class MeetingContextSourceRef(StrictModel):
    kind: MeetingContextSourceKind = MEETING_CONTEXT_SOURCE_KIND
    ref_id: UUID
    excerpt: str = Field(default="", max_length=EXCERPT_MAX_LENGTH)

    @field_validator("excerpt")
    @classmethod
    def _strip_excerpt(cls, value: str) -> str:
        return value.strip()


class MeetingContextChunk(StrictModel):
    """Map-stage compact context for one transcript chunk."""

    chunk_id: str = Field(min_length=1, max_length=64)
    purpose_fragments: list[str] = Field(default_factory=list, max_length=8)
    workstreams: list[MeetingContextWorkstream] = Field(
        default_factory=list, max_length=WORKSTREAMS_MAX
    )
    decisions_or_outcomes: list[str] = Field(default_factory=list, max_length=OUTCOMES_MAX)
    central_domain_terms: list[str] = Field(default_factory=list, max_length=CENTRAL_TERMS_MAX)
    incidental_terms: list[str] = Field(default_factory=list, max_length=INCIDENTAL_TERMS_MAX)
    source_turn_ids: list[UUID] = Field(default_factory=list)

    @field_validator("chunk_id")
    @classmethod
    def _strip_chunk_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("chunk_id must be non-empty")
        return stripped

    @field_validator(
        "purpose_fragments",
        "decisions_or_outcomes",
        "central_domain_terms",
        "incidental_terms",
    )
    @classmethod
    def _strip_string_lists(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if str(item).strip()]
        return cleaned

    @field_validator("source_turn_ids")
    @classmethod
    def _unique_ids(cls, value: list[UUID]) -> list[UUID]:
        if len(value) != len(set(value)):
            raise ValueError("source_turn_ids must be unique")
        return value


class MeetingContextDocument(StrictModel):
    """Reduce-stage whole-meeting context. Gate-eligible after embed + freshness."""

    summary_text: str = Field(min_length=1, max_length=SUMMARY_TEXT_MAX)
    purpose: str = Field(min_length=1, max_length=PURPOSE_MAX_LENGTH)
    workstreams: list[MeetingContextWorkstream] = Field(
        default_factory=list, max_length=WORKSTREAMS_MAX
    )
    decisions_or_outcomes: list[str] = Field(default_factory=list, max_length=OUTCOMES_MAX)
    central_domain_terms: list[str] = Field(default_factory=list, max_length=CENTRAL_TERMS_MAX)
    incidental_terms: list[str] = Field(default_factory=list, max_length=INCIDENTAL_TERMS_MAX)
    source_turn_ids: list[UUID] = Field(default_factory=list)
    source_refs: list[MeetingContextSourceRef] = Field(default_factory=list)

    @field_validator("summary_text", "purpose")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be non-empty")
        return stripped

    @field_validator("decisions_or_outcomes", "central_domain_terms", "incidental_terms")
    @classmethod
    def _strip_lists(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if str(item).strip()]

    @field_validator("source_turn_ids")
    @classmethod
    def _unique_ids(cls, value: list[UUID]) -> list[UUID]:
        if len(value) != len(set(value)):
            raise ValueError("source_turn_ids must be unique")
        return value

    @model_validator(mode="after")
    def _bounds_and_theme_rule(self) -> MeetingContextDocument:
        sentences = count_sentences(self.summary_text)
        if sentences < SUMMARY_SENTENCES_MIN or sentences > SUMMARY_SENTENCES_MAX:
            raise ValueError(
                f"summary_text must have {SUMMARY_SENTENCES_MIN}–"
                f"{SUMMARY_SENTENCES_MAX} sentences, got {sentences}"
            )
        if not self.purpose.strip() and not self.workstreams:
            raise ValueError("purpose and workstreams cannot both be empty")
        for outcome in self.decisions_or_outcomes:
            if len(outcome) > OUTCOME_TEXT_MAX:
                raise ValueError("decision/outcome exceeds max length")
        for term in (*self.central_domain_terms, *self.incidental_terms):
            if len(term) > TERM_MAX_LENGTH:
                raise ValueError("term exceeds max length")
        overlap = set(t.casefold() for t in self.central_domain_terms) & set(
            t.casefold() for t in self.incidental_terms
        )
        if overlap:
            raise ValueError(
                "central_domain_terms and incidental_terms must be disjoint"
            )
        return self


class MeetingContextReduceDocument(StrictModel):
    """LLM reduce output: semantic fields plus chunk citations. Provenance attached after."""

    summary_text: str = Field(min_length=1, max_length=SUMMARY_TEXT_MAX)
    purpose: str = Field(min_length=1, max_length=PURPOSE_MAX_LENGTH)
    workstreams: list[MeetingContextReduceWorkstream] = Field(
        default_factory=list, max_length=WORKSTREAMS_MAX
    )
    decisions_or_outcomes: list[str] = Field(default_factory=list, max_length=OUTCOMES_MAX)
    central_domain_terms: list[str] = Field(default_factory=list, max_length=CENTRAL_TERMS_MAX)
    incidental_terms: list[str] = Field(default_factory=list, max_length=INCIDENTAL_TERMS_MAX)

    @field_validator("summary_text", "purpose")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be non-empty")
        return stripped

    @field_validator("decisions_or_outcomes")
    @classmethod
    def _strip_outcomes(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value if str(item).strip()]

    @field_validator("central_domain_terms", "incidental_terms")
    @classmethod
    def _sanitize_terms(cls, value: list[str]) -> list[str]:
        return sanitize_meeting_context_terms(value)

    @model_validator(mode="after")
    def _bounds_and_theme_rule(self) -> MeetingContextReduceDocument:
        sentences = count_sentences(self.summary_text)
        if sentences < SUMMARY_SENTENCES_MIN or sentences > SUMMARY_SENTENCES_MAX:
            raise ValueError(
                f"summary_text must have {SUMMARY_SENTENCES_MIN}–"
                f"{SUMMARY_SENTENCES_MAX} sentences, got {sentences}"
            )
        if not self.purpose.strip() and not self.workstreams:
            raise ValueError("purpose and workstreams cannot both be empty")
        overlap = set(t.casefold() for t in self.central_domain_terms) & set(
            t.casefold() for t in self.incidental_terms
        )
        if overlap:
            raise ValueError(
                "central_domain_terms and incidental_terms must be disjoint"
            )
        return self


def _unique_extend_uuids(dest: list[UUID], seen: set[UUID], ids: Sequence[UUID]) -> None:
    for item in ids:
        if item not in seen:
            seen.add(item)
            dest.append(item)


def turn_ids_from_meeting_context_chunks(
    chunks: Sequence[MeetingContextChunk],
) -> list[UUID]:
    ids: list[UUID] = []
    seen: set[UUID] = set()
    for chunk in chunks:
        for workstream in chunk.workstreams:
            _unique_extend_uuids(ids, seen, workstream.source_turn_ids)
        _unique_extend_uuids(ids, seen, chunk.source_turn_ids)
    return ids


def materialize_meeting_context_document(
    response: MeetingContextReduceDocument,
    chunks: Sequence[MeetingContextChunk],
) -> MeetingContextDocument:
    """Attach map-chunk turn UUIDs. Reduce LLM must not emit source_turn_ids."""
    if not chunks:
        raise ValueError("chunks must be non-empty")
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    unknown: list[str] = []
    for workstream in response.workstreams:
        unknown.extend(
            chunk_id for chunk_id in workstream.source_chunk_ids if chunk_id not in by_id
        )
    if unknown:
        raise ValueError(
            "unknown source_chunk_ids: " + ", ".join(dict.fromkeys(unknown))
        )

    stored_workstreams: list[MeetingContextWorkstream] = []
    for workstream in response.workstreams:
        if workstream.source_chunk_ids:
            selected = [by_id[chunk_id] for chunk_id in workstream.source_chunk_ids]
        else:
            selected = list(chunks)
        stored_workstreams.append(
            MeetingContextWorkstream(
                name=workstream.name,
                description=workstream.description,
                source_turn_ids=turn_ids_from_meeting_context_chunks(selected),
            )
        )

    source_turn_ids: list[UUID] = []
    seen: set[UUID] = set()
    for workstream in stored_workstreams:
        _unique_extend_uuids(source_turn_ids, seen, workstream.source_turn_ids)
    if not source_turn_ids:
        source_turn_ids = turn_ids_from_meeting_context_chunks(chunks)

    return MeetingContextDocument(
        summary_text=response.summary_text,
        purpose=response.purpose,
        workstreams=stored_workstreams,
        decisions_or_outcomes=response.decisions_or_outcomes,
        central_domain_terms=sanitize_meeting_context_terms(response.central_domain_terms),
        incidental_terms=sanitize_meeting_context_terms(response.incidental_terms),
        source_turn_ids=source_turn_ids,
        source_refs=[],
    )


def is_gate_eligible(
    *,
    pipeline_version: str,
    model_name: str,
    is_stale: bool,
    transcript_input_hash: str,
    expected_transcript_hash: str,
    context_source_text_hash: str,
    expected_context_hash: str,
    embedding_pipeline_version: str,
    expected_embedding_pipeline_version: str = MEETING_CONTEXT_EMBEDDING_PIPELINE_VERSION,
    has_embedding: bool,
    embedded_at_set: bool,
    embedding_source_text_hash: str = "",
    embedding_model_input_hash: str = "",
) -> bool:
    """True only for a current LLM meeting context with a current topic embedding."""
    if is_stale:
        return False
    if (pipeline_version or "").strip() != MEETING_CONTEXT_PIPELINE_VERSION:
        return False
    if (model_name or "").strip() in {"", MEETING_CONTEXT_STUB_MODEL_NAME}:
        return False
    if not has_embedding or not embedded_at_set:
        return False
    if (embedding_pipeline_version or "").strip() != expected_embedding_pipeline_version:
        return False
    if not _SHA256_HEX_RE.fullmatch(transcript_input_hash or ""):
        return False
    if not _SHA256_HEX_RE.fullmatch(expected_transcript_hash or ""):
        return False
    if transcript_input_hash != expected_transcript_hash:
        return False
    if not _SHA256_HEX_RE.fullmatch(context_source_text_hash or ""):
        return False
    if context_source_text_hash != expected_context_hash:
        return False
    if not (embedding_source_text_hash or "").strip():
        return False
    if not (embedding_model_input_hash or "").strip():
        return False
    if embedding_source_text_hash != expected_context_hash:
        return False
    return True


def _force_additional_properties_false(node: Any) -> None:
    if not isinstance(node, dict):
        return
    if node.get("type") == "object" or "properties" in node:
        node["additionalProperties"] = False
    for key, value in list(node.items()):
        if key in {"properties", "$defs", "definitions"} and isinstance(value, dict):
            for child in value.values():
                _force_additional_properties_false(child)
        elif key == "items":
            _force_additional_properties_false(value)
        elif key == "anyOf" and isinstance(value, list):
            for child in value:
                _force_additional_properties_false(child)


def meeting_context_chunk_json_schema() -> dict[str, Any]:
    schema = MeetingContextChunk.model_json_schema()
    _force_additional_properties_false(schema)
    schema["additionalProperties"] = False
    return {"name": "meeting_context_chunk", "schema": schema}


def meeting_context_document_json_schema() -> dict[str, Any]:
    schema = MeetingContextReduceDocument.model_json_schema()
    _force_additional_properties_false(schema)
    schema["additionalProperties"] = False
    return {"name": "meeting_context_document", "schema": schema}
