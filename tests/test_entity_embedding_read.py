"""Currentness helpers for EntitySummary embeddings."""

from __future__ import annotations

from uuid import uuid4

import pytest
from django.db import connection

from apps.analysis.entity_embedding_pipeline import run_entity_embedding_pipeline
from apps.analysis.entity_embedding_read import (
    current_embeddings_queryset,
    embedding_provenance_for_summary,
    summary_embedding_is_current,
)
from apps.analysis.models import EntityCategory, EntityDictionary, EntitySummary
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project
from src.embeddings.cohort import load_production_embedding_cohort
from src.embeddings.fake import FakeEmbeddingProvider

pytestmark = pytest.mark.django_db


def _require_postgres() -> None:
    if connection.vendor != "postgresql":
        pytest.skip("pgvector currentness tests require PostgreSQL")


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


def test_summary_embedding_is_current_without_vector_does_not_crash() -> None:
    project = Project.objects.create(name="embed-current-empty")
    summary = _summary(project, "Deadline is September.")
    assert summary_embedding_is_current(summary) is False
    assert embedding_provenance_for_summary(summary) is None


def test_current_row_missing_hashes_and_stale_cohort() -> None:
    _require_postgres()
    project = Project.objects.create(name="embed-current-pg")
    summary = _summary(project, "We will complete the cloud migration in September.")
    cohort = load_production_embedding_cohort()
    provider = FakeEmbeddingProvider()
    run_entity_embedding_pipeline(project, cohort=cohort, provider=provider)
    summary.refresh_from_db()

    assert summary_embedding_is_current(summary) is True
    assert embedding_provenance_for_summary(summary) is not None
    assert current_embeddings_queryset(
        EntitySummary.objects.filter(pk=summary.pk), cohort=cohort
    ).exists()

    summary.embedding_source_text_hash = ""
    summary.embedding_model_input_hash = ""
    summary.save(
        update_fields=["embedding_source_text_hash", "embedding_model_input_hash"]
    )
    assert summary_embedding_is_current(summary) is False
    assert embedding_provenance_for_summary(summary) is None
    assert not current_embeddings_queryset(
        EntitySummary.objects.filter(pk=summary.pk), cohort=cohort
    ).exists()

    run_entity_embedding_pipeline(project, cohort=cohort, provider=provider)
    summary.refresh_from_db()
    summary.embedding_model_revision = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    summary.save(update_fields=["embedding_model_revision"])
    assert summary_embedding_is_current(summary) is False
    assert current_embeddings_queryset(
        EntitySummary.objects.filter(pk=summary.pk), cohort=cohort
    ).count() == 0


def test_provider_path_detects_text_change_when_stored_hashes_lag() -> None:
    _require_postgres()
    project = Project.objects.create(name="embed-hash-lag")
    summary = _summary(project, "We will complete the cloud migration in September.")
    cohort = load_production_embedding_cohort()
    provider = FakeEmbeddingProvider()
    run_entity_embedding_pipeline(project, cohort=cohort, provider=provider)
    summary.refresh_from_db()

    summary.summary_text = "We will complete the cloud migration in October."
    summary.save(update_fields=["summary_text"])
    summary.refresh_from_db()

    assert summary_embedding_is_current(summary) is True
    assert summary_embedding_is_current(summary, provider=provider) is False
