"""Tests for compact NER history prune and dictionary orphan cleanup."""

from __future__ import annotations

from io import StringIO

import pytest
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.urls import reverse
from django.utils import timezone

from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    NerRunHistory,
)
from apps.analysis.services import (
    build_review_hygiene_stats,
    delete_orphan_dictionary_entities,
    delete_soft_superseded_mentions,
    list_ner_run_history,
    materialize_ner_run_history_for_meeting,
    run_prune_superseded_ner_history,
    supersede_active_non_gold_mentions,
)
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting
from apps.projects.models import Project, ProjectMembership


@pytest.mark.django_db
def test_supersede_writes_history_hard_deletes_and_cleans_orphans() -> None:
    project = Project.objects.create(name="Prune Orphans")
    meeting = Meeting.objects.create(project=project, title="Meeting")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t1",
        start_s=0,
        end_s=1,
        text="CRM",
    )
    keep = EntityDictionary.objects.create(
        project=project,
        canonical_name="Bitrix24",
        category=EntityCategory.SYSTEM,
    )
    orphan = EntityDictionary.objects.create(
        project=project,
        canonical_name="Lengraph",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=orphan,
        mention_text="Lengraph",
        normalized_text="Lengraph",
        category=EntityCategory.SYSTEM,
        pipeline_version="v1",
        confidence=0.9,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=keep,
        mention_text="Bitrix",
        normalized_text="Bitrix",
        category=EntityCategory.SYSTEM,
        pipeline_version="v1",
        confidence=0.91,
        is_gold=True,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )

    count = supersede_active_non_gold_mentions(meeting, pipeline_version="v2")
    assert count == 1
    assert NerRunHistory.objects.filter(meeting=meeting).count() == 1
    assert not EntityDictionary.objects.filter(id=orphan.id).exists()
    assert EntityDictionary.objects.filter(id=keep.id).exists()
    assert EntityMention.objects.filter(meeting=meeting, is_gold=True).count() == 1
    assert not EntityMention.objects.filter(
        meeting=meeting,
        is_gold=False,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    ).exists()


@pytest.mark.django_db
def test_inline_editor_entity_select_includes_unused_entities(client) -> None:
    user = get_user_model().objects.create_user(
        email="editor-orphans@example.com",
        password="password",
    )
    project = Project.objects.create(name="Editor Orphans")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    meeting = Meeting.objects.create(project=project, title="Editor")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t1",
        start_s=0,
        end_s=1,
        text="CRM",
    )
    active_entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Active CRM",
        category=EntityCategory.SYSTEM,
    )
    unused_entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Orphan CRM",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=active_entity,
        mention_text="CRM",
        normalized_text="CRM",
        category=EntityCategory.SYSTEM,
        needs_human_review=True,
        confidence=0.5,
    )

    client.force_login(user)
    response = client.get(reverse("analysis:inline_editor", args=[meeting.id]))
    assert response.status_code == 200
    entity_ids = {str(entity.id) for entity in response.context["entities"]}
    assert str(active_entity.id) in entity_ids
    assert str(unused_entity.id) in entity_ids


@pytest.mark.django_db
def test_prune_superseded_ner_history_command_materializes_and_deletes() -> None:
    project = Project.objects.create(name="Backfill History")
    meeting = Meeting.objects.create(project=project, title="Legacy soft")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t1",
        start_s=0,
        end_s=1,
        text="CRM",
    )
    orphan = EntityDictionary.objects.create(
        project=project,
        canonical_name="Landgraf",
        category=EntityCategory.SYSTEM,
    )
    stamp = timezone.now().isoformat()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=orphan,
        mention_text="Landgraf",
        normalized_text="Landgraf",
        category=EntityCategory.SYSTEM,
        pipeline_version="web-live-ner-v1",
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.8,
        raw_payload={
            "superseded_by_reimport_at": stamp,
            "superseded_reason": "superseded_by_reimport",
            "run_duration_sec": 42.0,
        },
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="manual",
        normalized_text="manual",
        category=EntityCategory.SYSTEM,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.4,
        raw_payload={"note": "human reject"},
    )

    created = materialize_ner_run_history_for_meeting(meeting)
    assert created == 1
    assert NerRunHistory.objects.filter(meeting=meeting).count() == 1
    # Idempotent second pass.
    assert materialize_ner_run_history_for_meeting(meeting) == 0

    deleted = delete_soft_superseded_mentions(meeting=meeting)
    assert deleted == 1
    assert EntityMention.objects.filter(meeting=meeting).count() == 1
    assert delete_orphan_dictionary_entities(project=project) == 1
    assert not EntityDictionary.objects.filter(id=orphan.id).exists()

    runs = list_ner_run_history(meeting)
    assert len(runs) == 1
    assert runs[0]["status"] == "rejected"
    assert runs[0]["mention_count"] == 1
    assert runs[0]["duration_sec"] == 42.0

    out = StringIO()
    call_command("prune_superseded_ner_history", stdout=out)
    assert "meetings=0" in out.getvalue()


@pytest.mark.django_db
def test_build_review_hygiene_stats_counts() -> None:
    project = Project.objects.create(name="Hygiene Stats")
    meeting = Meeting.objects.create(project=project, title="Stats")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t1",
        start_s=0,
        end_s=1,
        text="CRM",
    )
    active_entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Active",
        category=EntityCategory.SYSTEM,
    )
    EntityDictionary.objects.create(
        project=project,
        canonical_name="Orphan",
        category=EntityCategory.SYSTEM,
    )
    EntityDictionary.objects.create(
        canonical_name="Global Tool",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=active_entity,
        mention_text="Active",
        normalized_text="Active",
        category=EntityCategory.SYSTEM,
        confidence=0.9,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="human-reject",
        normalized_text="human-reject",
        category=EntityCategory.SYSTEM,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.3,
        raw_payload={"note": "human"},
    )
    stamp = timezone.now().isoformat()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="soft",
        normalized_text="soft",
        category=EntityCategory.SYSTEM,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.7,
        raw_payload={"superseded_by_reimport_at": stamp},
    )
    NerRunHistory.objects.create(
        meeting=meeting,
        run_at=timezone.now(),
        pipeline_version="v1",
        mention_count=10,
    )

    stats = build_review_hygiene_stats(
        accessible_meetings=Meeting.objects.filter(id=meeting.id),
    )
    assert stats["dictionary_total"] == 3
    assert stats["dictionary_project"] == 2
    assert stats["dictionary_global"] == 1
    assert stats["dictionary_orphans"] == 2  # Orphan + Global Tool
    assert stats["mentions_active"] == 1
    assert stats["mentions_rejected"] == 1
    assert stats["mentions_soft_superseded"] == 1
    assert stats["ner_run_history_rows"] == 1
    assert stats["prune_pending"] is True


@pytest.mark.django_db
def test_review_queue_shows_hygiene_stats_and_prune_button(client) -> None:
    user = get_user_model().objects.create_user(
        email="hygiene-pm@example.com",
        password="password",
    )
    project = Project.objects.create(name="Hygiene UI")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    meeting = Meeting.objects.create(project=project, title="UI")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t1",
        start_s=0,
        end_s=1,
        text="x",
    )
    stamp = timezone.now().isoformat()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="soft",
        normalized_text="soft",
        category=EntityCategory.SYSTEM,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.5,
        needs_human_review=False,
        raw_payload={"superseded_by_reimport_at": stamp},
    )

    client.force_login(user)
    response = client.get(reverse("analysis:review_queue"))
    assert response.status_code == 200
    html = response.content.decode()
    assert "Soft-superseded" in html
    assert "Prune NER history" in html
    assert response.context["hygiene_stats"]["mentions_soft_superseded"] == 1
    assert response.context["can_prune_ner_history"] is True


@pytest.mark.django_db
def test_prune_ner_history_view_pm_success_viewer_forbidden(client) -> None:
    User = get_user_model()
    pm = User.objects.create_user(email="prune-pm@example.com", password="password")
    viewer = User.objects.create_user(
        email="prune-viewer@example.com", password="password"
    )
    project = Project.objects.create(name="Prune View")
    ProjectMembership.objects.create(
        project=project,
        user=pm,
        is_project_manager=True,
        display_name=pm.email,
    )
    ProjectMembership.objects.create(
        project=project,
        user=viewer,
        is_project_manager=False,
        display_name=viewer.email,
    )
    meeting = Meeting.objects.create(project=project, title="Legacy")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t1",
        start_s=0,
        end_s=1,
        text="x",
    )
    orphan = EntityDictionary.objects.create(
        project=project,
        canonical_name="Dead",
        category=EntityCategory.SYSTEM,
    )
    stamp = timezone.now().isoformat()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=orphan,
        mention_text="Dead",
        normalized_text="Dead",
        category=EntityCategory.SYSTEM,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.6,
        raw_payload={
            "superseded_by_reimport_at": stamp,
            "run_duration_sec": 12.0,
        },
    )

    url = reverse("analysis:prune_superseded_ner_history")
    client.force_login(viewer)
    forbidden = client.post(url)
    assert forbidden.status_code == 403

    client.force_login(pm)
    response = client.post(url)
    assert response.status_code == 302
    assert response.url == reverse("analysis:review_queue")
    assert NerRunHistory.objects.filter(meeting=meeting).count() == 1
    assert not EntityMention.objects.filter(
        meeting=meeting,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    ).exists()
    assert not EntityDictionary.objects.filter(id=orphan.id).exists()


@pytest.mark.django_db
def test_run_prune_shared_helper_empty_backlog() -> None:
    project = Project.objects.create(name="Empty Prune")
    Meeting.objects.create(project=project, title="Clean")
    result = run_prune_superseded_ner_history(dry_run=False)
    assert result == {
        "meetings_touched": 0,
        "history_rows": 0,
        "mentions_deleted": 0,
        "orphans_deleted": 0,
    }


@pytest.mark.django_db
def test_prune_command_uses_shared_helper_end_to_end() -> None:
    project = Project.objects.create(name="CLI Shared")
    meeting = Meeting.objects.create(project=project, title="Legacy")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t1",
        start_s=0,
        end_s=1,
        text="x",
    )
    stamp = timezone.now().isoformat()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="soft",
        normalized_text="soft",
        category=EntityCategory.SYSTEM,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.5,
        raw_payload={"superseded_by_reimport_at": stamp, "run_duration_sec": 3},
    )
    out = StringIO()
    call_command("prune_superseded_ner_history", stdout=out)
    text = out.getvalue()
    assert "meetings=1" in text
    assert "mentions_deleted=1" in text
    assert NerRunHistory.objects.filter(meeting=meeting).count() == 1
