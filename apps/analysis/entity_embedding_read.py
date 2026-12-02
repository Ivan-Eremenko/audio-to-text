"""Cohort-safe reads of EntitySummary embeddings."""

from __future__ import annotations

from django.db.models import Q, QuerySet

from apps.analysis.entity_embedding_pipeline import (
    current_embedding_q,
    is_current_summary,
    provenance_mismatch_q,
    summaries_for_project,
)
from apps.analysis.models import EntitySummary
from src.embeddings.provenance import EmbeddingProvenance
from src.embeddings.cohort import EmbeddingCohort, load_production_embedding_cohort
from src.embeddings.provider import EmbeddingProvider


def current_embeddings_queryset(
    queryset: QuerySet | None = None,
    *,
    cohort: EmbeddingCohort | None = None,
) -> QuerySet:
    """Rows whose stored vector matches the production (or given) cohort.

    Requires a non-null vector, full cohort provenance, and both embedding
    hashes. ``embedding__isnull=False`` is not sufficient and must not be
    used for retrieval. Cosine search must start from this helper.

    This is the DB-checked currentness definition shared by coverage, diagnostics,
    read metadata, and retrieval. A later edit to ``summary_text`` that left the
    stored hashes unchanged is only detectable via ``provider.prepare()``.
    """
    cohort = cohort or load_production_embedding_cohort()
    qs = queryset if queryset is not None else EntitySummary.objects.all()
    return (
        qs.filter(current_embedding_q(cohort))
        .exclude(embedding=None)
        .exclude(Q(embedding_source_text_hash="") | Q(embedding_model_input_hash=""))
    )


def embedding_provenance_for_summary(
    summary: EntitySummary,
    *,
    cohort: EmbeddingCohort | None = None,
) -> EmbeddingProvenance | None:
    if (
        summary.embedding is None
        or not (summary.embedding_source_text_hash or "").strip()
        or not (summary.embedding_model_input_hash or "").strip()
    ):
        return None
    cohort = cohort or load_production_embedding_cohort()
    return EmbeddingProvenance.model_validate(
        {
            "model_id": summary.embedding_model_id,
            "model_revision": summary.embedding_model_revision,
            "dimensions": int(summary.embedding_dimensions or 0),
            "normalization_version": summary.embedding_normalization_version,
            "input_hash": summary.embedding_model_input_hash,
            "input_prefix_policy": summary.embedding_input_prefix_policy or None,
            "max_input_tokens": summary.embedding_max_input_tokens,
            "truncation_policy": summary.embedding_truncation_policy or None,
            "source_text_hash": summary.embedding_source_text_hash or None,
            "model_input_hash": summary.embedding_model_input_hash,
            "input_truncated": summary.embedding_input_truncated,
            "pipeline_version": summary.embedding_pipeline_version or None,
        }
    )


def summary_embedding_is_current(
    summary: EntitySummary,
    *,
    cohort: EmbeddingCohort | None = None,
    provider: EmbeddingProvider | None = None,
) -> bool:
    """Return whether ``summary`` has a current embedding.

    Without ``provider``, this is DB-checked currentness: cohort match plus
    both stored hashes, via ``current_embeddings_queryset``. With ``provider``,
    hashes are recomputed from ``summary.summary_text`` so a text change that
    left stale hashes in place is detected.
    """
    cohort = cohort or load_production_embedding_cohort()
    if summary.embedding is None:
        return False
    if provider is None:
        return current_embeddings_queryset(
            EntitySummary.objects.filter(pk=summary.pk),
            cohort=cohort,
        ).exists()
    prepared = provider.prepare(summary.summary_text, cohort)
    return is_current_summary(summary, prepared, cohort)


def count_actionable_summaries(
    project,
    cohort: EmbeddingCohort,
    *,
    provider: EmbeddingProvider | None = None,
) -> int:
    """Missing, provenance-stale, or hash-stale rows that still need encoding."""
    qs = summaries_for_project(project)
    obvious = qs.filter(provenance_mismatch_q(cohort)).count()
    if provider is None:
        maybe = qs.exclude(provenance_mismatch_q(cohort)).filter(
            Q(embedding_source_text_hash="") | Q(embedding_model_input_hash="")
        )
        return obvious + maybe.count()
    extra = 0
    for summary in qs.exclude(provenance_mismatch_q(cohort)).iterator():
        prepared = provider.prepare(summary.summary_text, cohort)
        if not is_current_summary(summary, prepared, cohort):
            extra += 1
    return obvious + extra


def project_embedding_coverage(project, *, cohort: EmbeddingCohort | None = None) -> dict:
    cohort = cohort or load_production_embedding_cohort()
    qs = summaries_for_project(project)
    total = qs.count()
    current = current_embeddings_queryset(qs, cohort=cohort).count()
    missing = qs.filter(embedding__isnull=True).count()
    stale = max(total - current - missing, 0)
    return {
        "project_id": str(project.pk),
        "total": total,
        "current": current,
        "missing": missing,
        "stale": stale,
        "cohort_id": cohort.cohort_id,
    }
