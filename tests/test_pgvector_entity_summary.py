"""PostgreSQL/pgvector tests for EntitySummary embeddings."""

from __future__ import annotations

from io import StringIO
from uuid import uuid4

import pytest
from django.core.management import call_command
from django.db import connection
from django.db.models import Q

from apps.analysis.entity_embedding_pipeline import run_entity_embedding_pipeline
from apps.analysis.entity_embedding_read import (
    current_embeddings_queryset,
    project_embedding_coverage,
)
from apps.analysis.models import EntityCategory, EntityDictionary, EntitySummary
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project
from src.embeddings.cohort import load_production_embedding_cohort
from src.embeddings.fake import FakeEmbeddingProvider

pytestmark = pytest.mark.django_db


def _require_postgres() -> None:
    if connection.vendor != "postgresql":
        pytest.skip("pgvector tests require PostgreSQL")


def _summary(project, text: str) -> EntitySummary:
    meeting = Meeting.objects.create(
        project=project, title=f"M {uuid4().hex[:8]}", sample_id=uuid4().hex
    )
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="S")
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name=f"E {uuid4().hex[:6]}",
        category=EntityCategory.SYSTEM,
    )
    return EntitySummary.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        entity=entity,
        summary_text=text,
        relation_type="current_state",
        source_refs=[{"mention_id": str(uuid4()), "start_s": 0.5}],
    )


def test_pgvector_extension_and_dimension() -> None:
    _require_postgres()
    with connection.cursor() as cursor:
        cursor.execute("SELECT extname FROM pg_extension WHERE extname = %s", ["vector"])
        assert cursor.fetchone() is not None
        cursor.execute(
            """
            SELECT format_type(a.atttypid, a.atttypmod)
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            WHERE c.relname = %s AND a.attname = %s
            """,
            ["entity_summaries", "embedding"],
        )
        assert cursor.fetchone()[0] == "vector(1024)"


def test_pipeline_writes_current_vectors_and_skips_second_run() -> None:
    _require_postgres()
    project = Project.objects.create(name="pg-embed")
    left = _summary(project, "We will complete the cloud migration in September.")
    right = _summary(project, "We rejected the cloud migration; we will stay on-premises.")
    cohort = load_production_embedding_cohort()
    provider = FakeEmbeddingProvider()
    first = run_entity_embedding_pipeline(project, cohort=cohort, provider=provider)
    assert first.embedded == 2
    assert first.failed == 0
    left.refresh_from_db()
    right.refresh_from_db()
    assert left.embedding is not None
    assert len(left.embedding) == 1024
    assert left.embedding_model_id == cohort.model_id
    second = run_entity_embedding_pipeline(project, cohort=cohort, provider=provider)
    assert second.embedded == 0
    assert second.skipped_current == 2
    current = current_embeddings_queryset(
        EntitySummary.objects.filter(meeting__project=project),
        cohort=cohort,
    )
    assert current.count() == 2
    coverage = project_embedding_coverage(project, cohort=cohort)
    assert coverage["current"] == 2
    assert coverage["missing"] == 0


def test_stale_cohort_is_not_current() -> None:
    _require_postgres()
    project = Project.objects.create(name="pg-stale")
    summary = _summary(project, "The cloud migration deadline is September.")
    cohort = load_production_embedding_cohort()
    provider = FakeEmbeddingProvider()
    run_entity_embedding_pipeline(project, cohort=cohort, provider=provider)
    summary.refresh_from_db()
    summary.embedding_model_revision = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    summary.save(update_fields=["embedding_model_revision"])
    current = current_embeddings_queryset(
        EntitySummary.objects.filter(pk=summary.pk),
        cohort=cohort,
    )
    assert current.count() == 0
    assert EntitySummary.objects.filter(~Q(embedding=None), pk=summary.pk).exists()


def test_cosine_distance_operator() -> None:
    _require_postgres()
    project = Project.objects.create(name="pg-cosine")
    left = _summary(project, "We will complete the cloud migration in September.")
    _summary(project, "A rollback plan is required before the cloud migration starts.")
    cohort = load_production_embedding_cohort()
    run_entity_embedding_pipeline(
        project, cohort=cohort, provider=FakeEmbeddingProvider()
    )
    left.refresh_from_db()
    literal = "[" + ",".join(str(float(value)) for value in left.embedding) + "]"
    with connection.cursor() as cursor:
        cursor.execute(
            """
            SELECT id FROM entity_summaries
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT 1
            """,
            [literal],
        )
        nearest = cursor.fetchone()[0]
    assert str(nearest) == str(left.id)


def test_hnsw_index_absent_by_default() -> None:
    _require_postgres()
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT indexname FROM pg_indexes WHERE indexname = %s",
            ["entity_summaries_embedding_hnsw_idx"],
        )
        assert cursor.fetchone() is None
        cursor.execute(
            """
            EXPLAIN SELECT id FROM entity_summaries
            WHERE embedding IS NOT NULL
            ORDER BY embedding <=> %s::vector
            LIMIT 5
            """,
            ["[" + ",".join(["0"] * 1024) + "]"],
        )
        plan = " ".join(row[0] for row in cursor.fetchall())
        assert "hnsw" not in plan.lower()


def test_diagnose_reports_extension_and_coverage() -> None:
    _require_postgres()
    project = Project.objects.create(name="pg-diag")
    _summary(project, "We will complete the cloud migration in September.")
    stdout = StringIO()
    call_command("diagnose_entity_summary_embeddings", stdout=stdout)
    text = stdout.getvalue()
    assert "pgvector extension" in text
    assert "e5-large-query-l2-v1" in text
    assert str(project.id) in text
    assert "HNSW" in text


def test_transient_encode_retry_then_persist() -> None:
    _require_postgres()
    from src.embeddings.errors import EmbeddingTransientError

    project = Project.objects.create(name="pg-retry")
    _summary(project, "We will complete the cloud migration in September.")
    cohort = load_production_embedding_cohort()
    inner = FakeEmbeddingProvider()

    class Flaky:
        def __init__(self):
            self.calls = 0

        def prepare(self, text, cohort):
            return inner.prepare(text, cohort)

        def encode_prepared(self, prepared, cohort):
            self.calls += 1
            if self.calls == 1:
                raise EmbeddingTransientError("simulated oom")
            return inner.encode_prepared(prepared, cohort)

    flaky = Flaky()
    result = run_entity_embedding_pipeline(project, cohort=cohort, provider=flaky)
    assert result.embedded == 1
    assert result.failed == 0
    assert result.batches_retried >= 1
    assert flaky.calls >= 2


def test_text_change_invalidates_hash_skip() -> None:
    _require_postgres()
    project = Project.objects.create(name="pg-hash")
    summary = _summary(project, "We will complete the cloud migration in September.")
    cohort = load_production_embedding_cohort()
    provider = FakeEmbeddingProvider()
    first = run_entity_embedding_pipeline(project, cohort=cohort, provider=provider)
    assert first.embedded == 1
    summary.summary_text = "We will complete the cloud migration in October."
    summary.save(update_fields=["summary_text"])
    second = run_entity_embedding_pipeline(project, cohort=cohort, provider=provider)
    assert second.embedded == 1
    assert second.skipped_current == 0
