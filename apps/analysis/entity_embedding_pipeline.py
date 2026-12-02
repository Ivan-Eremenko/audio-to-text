"""Idempotent EntitySummary embedding pipeline (no LLM)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from django.db import connection, transaction
from django.utils import timezone

from apps.analysis.models import EntitySummary
from src.embeddings.cohort import EmbeddingCohort
from src.embeddings.errors import (
    EmbeddingConfigError,
    EmbeddingTransientError,
    EmbeddingValidationError,
)
from src.embeddings.input import PreparedEmbeddingInput
from src.embeddings.provider import EmbeddingProvider, validate_embedding_vector

logger = logging.getLogger(__name__)


def _ensure_pgvector_registered() -> None:
    if connection.vendor != "postgresql":
        return
    try:
        from pgvector.psycopg2 import register_vector
    except ImportError:
        return
    raw = getattr(connection, "connection", None)
    if raw is None:
        return
    try:
        register_vector(raw)
    except Exception:  # noqa: BLE001 - missing extension is raised elsewhere
        return


MAX_BATCH_RETRIES = 3
PROVENANCE_UPDATE_FIELDS = (
    "embedding",
    "embedding_model_id",
    "embedding_model_revision",
    "embedding_dimensions",
    "embedding_normalization_version",
    "embedding_input_prefix_policy",
    "embedding_max_input_tokens",
    "embedding_truncation_policy",
    "embedding_source_text_hash",
    "embedding_model_input_hash",
    "embedding_input_truncated",
    "embedding_source_token_count",
    "embedding_pipeline_version",
    "embedded_at",
)


class EmbeddingBackendError(RuntimeError):
    """Non-PostgreSQL backends cannot persist vectors."""


@dataclass
class EntityEmbeddingPipelineResult:
    selected: int = 0
    embedded: int = 0
    skipped_current: int = 0
    failed: int = 0
    batches_total: int = 0
    batches_processed: int = 0
    batches_retried: int = 0
    failed_rows: list[dict[str, Any]] = field(default_factory=list)
    truncated: int = 0

    @property
    def ok(self) -> bool:
        return self.failed == 0


def provenance_mismatch_q(cohort: EmbeddingCohort):
    from django.db.models import Q

    return (
        Q(embedding__isnull=True)
        | ~Q(embedding_model_id=cohort.model_id)
        | ~Q(embedding_model_revision=cohort.model_revision)
        | ~Q(embedding_dimensions=cohort.dimensions)
        | ~Q(embedding_normalization_version=cohort.normalization_version)
        | ~Q(embedding_input_prefix_policy=cohort.input_prefix_policy)
        | ~Q(embedding_max_input_tokens=cohort.max_input_tokens)
        | ~Q(embedding_truncation_policy=cohort.truncation_policy)
        | ~Q(embedding_pipeline_version=cohort.pipeline_version)
    )


def current_embedding_q(cohort: EmbeddingCohort):
    from django.db.models import Q

    return (
        Q(embedding__isnull=False)
        & Q(embedding_model_id=cohort.model_id)
        & Q(embedding_model_revision=cohort.model_revision)
        & Q(embedding_dimensions=cohort.dimensions)
        & Q(embedding_normalization_version=cohort.normalization_version)
        & Q(embedding_input_prefix_policy=cohort.input_prefix_policy)
        & Q(embedding_max_input_tokens=cohort.max_input_tokens)
        & Q(embedding_truncation_policy=cohort.truncation_policy)
        & Q(embedding_pipeline_version=cohort.pipeline_version)
    )


def summaries_for_project(project):
    return EntitySummary.objects.filter(meeting__project=project).select_related("meeting")


def count_missing_or_stale(project, cohort: EmbeddingCohort) -> int:
    qs = summaries_for_project(project)
    obvious = qs.filter(provenance_mismatch_q(cohort)).count()
    maybe_current = qs.exclude(provenance_mismatch_q(cohort))
    extra = 0
    for summary in maybe_current.only(
        "id",
        "summary_text",
        "embedding_source_text_hash",
        "embedding_model_input_hash",
    ):
        # Hash re-check is done by callers with a provider; this count is a
        # lower bound used by the runner. Exact hash checks happen in run.
        if not summary.embedding_source_text_hash or not summary.embedding_model_input_hash:
            extra += 1
    return obvious + extra


def is_current_summary(
    summary: EntitySummary,
    prepared: PreparedEmbeddingInput,
    cohort: EmbeddingCohort,
) -> bool:
    if summary.embedding is None:
        return False
    return (
        summary.embedding_model_id == cohort.model_id
        and summary.embedding_model_revision == cohort.model_revision
        and summary.embedding_dimensions == cohort.dimensions
        and summary.embedding_normalization_version == cohort.normalization_version
        and summary.embedding_input_prefix_policy == cohort.input_prefix_policy
        and summary.embedding_max_input_tokens == cohort.max_input_tokens
        and summary.embedding_truncation_policy == cohort.truncation_policy
        and summary.embedding_pipeline_version == cohort.pipeline_version
        and summary.embedding_source_text_hash == prepared.source_text_hash
        and summary.embedding_model_input_hash == prepared.model_input_hash
    )


def _apply_row(
    summary: EntitySummary,
    vector: list[float],
    prepared: PreparedEmbeddingInput,
    cohort: EmbeddingCohort,
) -> None:
    validate_embedding_vector(vector, dimensions=cohort.dimensions)
    summary.embedding = vector
    summary.embedding_model_id = cohort.model_id
    summary.embedding_model_revision = cohort.model_revision
    summary.embedding_dimensions = cohort.dimensions
    summary.embedding_normalization_version = cohort.normalization_version
    summary.embedding_input_prefix_policy = cohort.input_prefix_policy
    summary.embedding_max_input_tokens = cohort.max_input_tokens
    summary.embedding_truncation_policy = cohort.truncation_policy
    summary.embedding_source_text_hash = prepared.source_text_hash
    summary.embedding_model_input_hash = prepared.model_input_hash
    summary.embedding_input_truncated = prepared.input_truncated
    summary.embedding_source_token_count = prepared.source_token_count
    summary.embedding_pipeline_version = cohort.pipeline_version
    summary.embedded_at = timezone.now()
    summary.save(update_fields=list(PROVENANCE_UPDATE_FIELDS))


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, (EmbeddingTransientError, MemoryError, OSError)):
        return True
    if isinstance(exc, EmbeddingValidationError | EmbeddingConfigError):
        return False
    message = str(exc).lower()
    return any(token in message for token in ("out of memory", "oom", "cuda", "mps"))


def _encode_chunk(
    provider: EmbeddingProvider,
    chunk: list[tuple[EntitySummary, PreparedEmbeddingInput]],
    cohort: EmbeddingCohort,
    result: EntityEmbeddingPipelineResult,
    *,
    retries_left: int,
) -> tuple[
    list[tuple[EntitySummary, PreparedEmbeddingInput, list[float]]],
    list[tuple[EntitySummary, PreparedEmbeddingInput]],
]:
    if not chunk:
        return [], []
    try:
        vectors = provider.encode_prepared([prepared for _s, prepared in chunk], cohort)
        if len(vectors) != len(chunk):
            raise EmbeddingValidationError("provider returned unexpected batch size")
        result.batches_processed += 1
        return [
            (summary, prepared, vector)
            for (summary, prepared), vector in zip(chunk, vectors, strict=True)
        ], []
    except Exception as exc:  # noqa: BLE001 - classify retry vs isolate
        transient = _is_transient(exc)
        if transient and len(chunk) > 1:
            result.batches_retried += 1
            mid = max(1, len(chunk) // 2)
            left_ok, left_fail = _encode_chunk(
                provider, chunk[:mid], cohort, result, retries_left=MAX_BATCH_RETRIES
            )
            right_ok, right_fail = _encode_chunk(
                provider, chunk[mid:], cohort, result, retries_left=MAX_BATCH_RETRIES
            )
            return left_ok + right_ok, left_fail + right_fail
        if transient and retries_left > 0:
            result.batches_retried += 1
            time.sleep(0.05 * (MAX_BATCH_RETRIES - retries_left + 1))
            return _encode_chunk(
                provider, chunk, cohort, result, retries_left=retries_left - 1
            )
        logger.warning("Embedding chunk failed permanently: %s", exc)
        return [], list(chunk)


def run_entity_embedding_pipeline(
    project,
    *,
    cohort: EmbeddingCohort,
    provider: EmbeddingProvider,
    on_progress=None,
) -> EntityEmbeddingPipelineResult:
    """Encode missing/stale EntitySummary rows for one project.

    Permission-independent: the caller must already have narrowed the scope.
    """
    if connection.vendor != "postgresql":
        raise EmbeddingBackendError(
            "EntitySummary embeddings require PostgreSQL with pgvector "
            f"(vendor={connection.vendor})"
        )
    _ensure_pgvector_registered()

    result = EntityEmbeddingPipelineResult()
    queryset = summaries_for_project(project).order_by("id")
    to_embed: list[tuple[EntitySummary, PreparedEmbeddingInput]] = []
    for summary in queryset:
        try:
            prepared = provider.prepare(summary.summary_text, cohort)
        except Exception as exc:  # noqa: BLE001 - per-row isolation
            result.failed += 1
            result.failed_rows.append(
                {
                    "summary_id": str(summary.id),
                    "error_code": exc.__class__.__name__,
                }
            )
            continue
        if is_current_summary(summary, prepared, cohort):
            result.skipped_current += 1
            continue
        if prepared.input_truncated:
            result.truncated += 1
        to_embed.append((summary, prepared))

    result.selected = len(to_embed) + result.skipped_current + result.failed
    if on_progress is not None:
        on_progress(result)

    batch_size = max(1, cohort.batch_size)
    batches = [
        to_embed[index : index + batch_size]
        for index in range(0, len(to_embed), batch_size)
    ]
    result.batches_total = len(batches)

    for batch in batches:
        encoded, failed_items = _encode_chunk(
            provider,
            batch,
            cohort,
            result,
            retries_left=MAX_BATCH_RETRIES,
        )
        if failed_items:
            result.failed += len(failed_items)
            for summary, _prepared in failed_items:
                result.failed_rows.append(
                    {
                        "summary_id": str(summary.id),
                        "error_code": "EMBEDDING_BATCH_FAILED",
                    }
                )
        if encoded:
            try:
                with transaction.atomic():
                    for summary, prepared, vector in encoded:
                        _apply_row(summary, vector, prepared, cohort)
                        result.embedded += 1
            except Exception as exc:  # noqa: BLE001 - persist per-row instead
                logger.exception("Atomic embedding batch persist failed: %s", exc)
                for summary, prepared, vector in encoded:
                    try:
                        with transaction.atomic():
                            _apply_row(summary, vector, prepared, cohort)
                        result.embedded += 1
                    except Exception as row_exc:  # noqa: BLE001
                        result.failed += 1
                        result.failed_rows.append(
                            {
                                "summary_id": str(summary.id),
                                "error_code": row_exc.__class__.__name__,
                            }
                        )
        if on_progress is not None:
            on_progress(result)
    return result
