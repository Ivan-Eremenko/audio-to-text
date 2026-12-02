"""Topic embedding for MeetingSummary (ADR-016). Never writes EntitySummary."""

from __future__ import annotations

from dataclasses import dataclass

from django.db import connection
from django.utils import timezone

from apps.analysis.entity_embedding_pipeline import (
    EmbeddingBackendError,
    PROVENANCE_UPDATE_FIELDS,
    is_current_summary,
)
from apps.analysis.models import MeetingSummary
from src.contracts.meeting_context import meeting_context_embedding_source_text
from src.embeddings.cohort import EmbeddingCohort, load_meeting_context_embedding_cohort
from src.embeddings.provider import EmbeddingProvider, validate_embedding_vector


@dataclass
class MeetingContextEmbedResult:
    skipped_current: bool = False
    embedded: bool = False
    source_text: str = ""


def meeting_summary_source_text(row: MeetingSummary) -> str:
    return meeting_context_embedding_source_text(
        purpose=row.purpose or "",
        workstreams=row.workstreams or [],
        decisions_or_outcomes=row.decisions_or_outcomes or [],
    )


def is_current_meeting_context_embedding(
    row: MeetingSummary,
    prepared,
    cohort: EmbeddingCohort,
) -> bool:
    return is_current_summary(row, prepared, cohort)


def embed_meeting_summary(
    row: MeetingSummary,
    *,
    provider: EmbeddingProvider,
    cohort: EmbeddingCohort | None = None,
) -> MeetingContextEmbedResult:
    if connection.vendor != "postgresql":
        raise EmbeddingBackendError(
            "MeetingSummary topic embeddings require PostgreSQL with pgvector "
            f"(vendor={connection.vendor})"
        )
    cohort = cohort or load_meeting_context_embedding_cohort()
    source_text = meeting_summary_source_text(row)
    prepared = provider.prepare(source_text, cohort)
    result = MeetingContextEmbedResult(source_text=source_text)
    if is_current_meeting_context_embedding(row, prepared, cohort):
        result.skipped_current = True
        return result
    vectors = provider.encode_prepared([prepared], cohort)
    vector = vectors[0]
    validate_embedding_vector(vector, dimensions=cohort.dimensions)
    row.embedding = vector
    row.embedding_model_id = cohort.model_id
    row.embedding_model_revision = cohort.model_revision
    row.embedding_dimensions = cohort.dimensions
    row.embedding_normalization_version = cohort.normalization_version
    row.embedding_input_prefix_policy = cohort.input_prefix_policy
    row.embedding_max_input_tokens = cohort.max_input_tokens
    row.embedding_truncation_policy = cohort.truncation_policy
    row.embedding_source_text_hash = prepared.source_text_hash
    row.embedding_model_input_hash = prepared.model_input_hash
    row.embedding_input_truncated = prepared.input_truncated
    row.embedding_source_token_count = prepared.source_token_count
    row.embedding_pipeline_version = cohort.pipeline_version
    row.embedded_at = timezone.now()
    row.save(update_fields=list(PROVENANCE_UPDATE_FIELDS))
    result.embedded = True
    return result
