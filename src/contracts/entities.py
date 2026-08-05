"""Structured-output schemas for the future LLM/NER extraction agent."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

EntityCategory = Literal[
    "business_process",
    "system",
    "document",
    "requirement",
    "constraint",
    "metric",
    "role",
    "decision",
    "product_group",
]


class EntityMentionCandidate(BaseModel):
    """Single extracted entity mention with span and taxonomy metadata."""

    segment_id: str = ""
    speaker_label: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    mention_text: str
    normalized_name: str
    category: EntityCategory
    confidence: float = Field(ge=0.0, le=1.0, description="Self-reported model confidence, not calibrated probability or logits-derived score.",)
    extraction_evidence: str | None = Field(
            default=None,
            description=(
                "Short auditable rationale grounded in the source segment. "
                "Should explain why mention_text belongs to category. "
                "Not full chain-of-thought."
            ),
        )
    reasoning_summary: str | None = Field(
            default=None,
            description=(
                "Brief, user-visible explanation of the classification and normalization decision. "
                "Not full chain-of-thought; intended for debugging and annotation review."
            ),
        )
    needs_human_review: bool = False
    coref_resolved: bool = False
    canonical_name_hint: str | None = None
    context_evidence: str | None = None

    @field_validator("mention_text", "normalized_name")
    @classmethod
    def _non_empty_text(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("must be non-empty")
        return value


class ChunkExtractionResult(BaseModel):
    """Writer output for one transcript chunk window."""

    chunk_id: str = ""
    transcript_segment_ids: list[str] = Field(default_factory=list)
    entities: list[EntityMentionCandidate] = Field(default_factory=list)
    skipped_fragments: list[str | dict[str, Any]] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)


class EntityExtractionCheck(BaseModel):
    """Checker output listing issues in writer candidates."""

    missed_mentions: list[str] = Field(default_factory=list)
    invalid_spans: list[str] = Field(default_factory=list)
    wrong_categories: list[str] = Field(default_factory=list)
    hallucinated_entities: list[str] = Field(default_factory=list)
    normalization_conflicts: list[str] = Field(default_factory=list)
    verdict: Literal["pass", "repair_required", "fail"]


class ValidationIssue(BaseModel):
    """Single deterministic validation issue for a candidate or chunk."""

    issue_type: str
    message: str
    segment_id: str | None = None
    candidate_index: int | None = None


class ValidationReport(BaseModel):
    """Aggregate validation result for structured extraction output."""

    valid: bool
    issues: list[ValidationIssue] = Field(default_factory=list)


class GoldEntityMention(BaseModel):
    """Human-labeled ground-truth entity mention for gold NER datasets."""

    sample_id: str
    transcript_id: str | None = None
    turn_id: str | None = None
    segment_ids: list[str] = Field(default_factory=list)
    segment_id: str | None = None
    speaker_label: str | None = None
    start_time: float | None = None
    end_time: float | None = None
    mention_text: str
    normalized_name: str
    category: EntityCategory
    annotator: str = "manual"
    annotation_source: str = "manual"
    comment: str | None = None
    canonical_name: str | None = None
    mention_variants: list[str] = Field(default_factory=list)
    adjudication_status: str | None = None
    needs_human_review: bool = False
    coref_resolved: bool = False


class CanonicalEntity(BaseModel):
    """Grouped entities across multiple turns/mentions."""

    entity_id: str
    canonical_name: str
    category: EntityCategory
    mention_ids: list[str] = Field(default_factory=list)
    mention_variants: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    canonicalization_method: Literal["deterministic", "llm", "embedding", "manual"] = "deterministic"
    description: str | None = None


class CanonicalizationResult(BaseModel):
    """Aggregate result of a canonicalization run."""

    sample_id: str
    entities: list[CanonicalEntity] = Field(default_factory=list)
    unmerged_mention_ids: list[str] = Field(default_factory=list)
    notes: str | None = None
