"""Permissions and embedding metadata for EntitySummary reads."""

from __future__ import annotations

from uuid import uuid4

import pytest

from apps.analysis.entity_summary_read import (
    accessible_entity_summaries,
    embedding_read_metadata,
)
from apps.analysis.models import EntityCategory, EntityDictionary, EntitySummary
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project
from tests.test_permission_matrix import build_permission_matrix_fixture


def _summary(meeting, entity, meeting_speaker, *, text: str, start_s: float = 1.0):
    return EntitySummary.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        entity=entity,
        summary_text=text,
        relation_type="current_state",
        source_refs=[
            {
                "mention_id": str(uuid4()),
                "turn_id": None,
                "start_s": start_s,
                "excerpt": text,
            }
        ],
    )


@pytest.mark.django_db
def test_permissions_exclude_inaccessible_and_other_project() -> None:
    fixture = build_permission_matrix_fixture()
    entity = fixture.entities["project"]
    meeting = fixture.meetings["a"]
    other_meeting = fixture.meetings["other"]
    ms = fixture.meeting_speakers["a_viewer"]
    other_ms = fixture.meeting_speakers["other"]
    other_entity = fixture.entities["other"]
    _summary(meeting, entity, ms, text="visible")
    _summary(other_meeting, other_entity, other_ms, text="hidden")

    qs_viewer = accessible_entity_summaries(fixture.users["viewer"], fixture.project)
    meeting_ids = set(qs_viewer.values_list("meeting_id", flat=True))
    assert other_meeting.id not in meeting_ids
    assert accessible_entity_summaries(fixture.users["outsider"], fixture.project).count() == 0
    assert accessible_entity_summaries(
        fixture.users["pm"], fixture.other_project
    ).count() == 0
    pm_ids = set(
        accessible_entity_summaries(fixture.users["pm"], fixture.project).values_list(
            "meeting_id", flat=True
        )
    )
    assert other_meeting.id not in pm_ids
    assert meeting.id in pm_ids


@pytest.mark.django_db
def test_embedding_read_metadata_without_vector() -> None:
    project = Project.objects.create(name="embed-meta")
    meeting = Meeting.objects.create(project=project, title="M", sample_id="em1")
    entity = EntityDictionary.objects.create(
        project=project, canonical_name="E", category=EntityCategory.SYSTEM
    )
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="A")
    summary = _summary(meeting, entity, speaker, text="Deadline is September.")
    meta = embedding_read_metadata(summary)
    assert meta["has_vector"] is False
    assert meta["is_current"] is False
    assert meta["provenance"] is None
