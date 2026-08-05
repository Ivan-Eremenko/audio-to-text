"""Meeting delete (single + bulk): permissions, cascade, media cleanup."""

from __future__ import annotations

from pathlib import Path

import pytest
from django.urls import reverse

from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    MeetingAnalysisState,
)
from apps.meetings.models import Meeting
from apps.meetings.services import delete_meeting
from tests.test_permission_matrix import build_permission_matrix_fixture, login


@pytest.mark.django_db
def test_delete_meeting_removes_db_rows_media_and_orphans(settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    meeting_id = meeting.id

    MeetingAnalysisState.objects.create(
        meeting=meeting,
        ner_status=MeetingAnalysisState.NerStatus.REVIEW,
    )
    EntityMention.objects.create(
        meeting=meeting,
        mention_text="temp mention",
        normalized_text="temp mention",
        category=EntityCategory.SYSTEM,
        entity=fixture.entities["project"],
    )

    meeting_dir = Path(settings.MEDIA_ROOT) / "meetings" / str(meeting_id)
    meeting_dir.mkdir(parents=True)
    (meeting_dir / "audio.wav").write_bytes(b"RIFF")

    delete_meeting(meeting)

    assert not Meeting.objects.filter(id=meeting_id).exists()
    assert not MeetingAnalysisState.objects.filter(meeting_id=meeting_id).exists()
    assert not EntityMention.objects.filter(meeting_id=meeting_id).exists()
    assert not meeting_dir.exists()
    # Project entity still referenced by meeting B mentions must remain.
    assert EntityDictionary.objects.filter(id=fixture.entities["project"].id).exists()


@pytest.mark.django_db
def test_pm_can_delete_meeting_via_post(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["b"]
    meeting_id = meeting.id
    meeting_dir = Path(settings.MEDIA_ROOT) / "meetings" / str(meeting_id)
    meeting_dir.mkdir(parents=True)
    (meeting_dir / "transcript.json").write_text("{}", encoding="utf-8")

    login(client, fixture, "pm")
    response = client.post(reverse("meetings:delete", args=[meeting_id]))

    assert response.status_code == 302
    assert response.url == reverse("meetings:list")
    assert not Meeting.objects.filter(id=meeting_id).exists()
    assert not meeting_dir.exists()


@pytest.mark.django_db
def test_viewer_cannot_delete_meeting(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "viewer")
    meeting_id = fixture.meetings["a"].id

    response = client.post(reverse("meetings:delete", args=[meeting_id]))

    assert response.status_code == 403
    assert Meeting.objects.filter(id=meeting_id).exists()


@pytest.mark.django_db
def test_outsider_delete_returns_404(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "outsider")
    meeting_id = fixture.meetings["a"].id

    response = client.post(reverse("meetings:delete", args=[meeting_id]))

    assert response.status_code == 404
    assert Meeting.objects.filter(id=meeting_id).exists()


@pytest.mark.django_db
def test_bulk_delete_removes_only_editable_accessible(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "pm")
    keep_id = fixture.meetings["other"].id  # other project — inaccessible
    delete_a = fixture.meetings["a"].id
    delete_b = fixture.meetings["b"].id

    response = client.post(
        reverse("meetings:bulk_delete"),
        {"meeting_ids": [str(delete_a), str(delete_b), str(keep_id)]},
    )

    assert response.status_code == 302
    assert response.url == reverse("meetings:list")
    assert not Meeting.objects.filter(id=delete_a).exists()
    assert not Meeting.objects.filter(id=delete_b).exists()
    assert Meeting.objects.filter(id=keep_id).exists()


@pytest.mark.django_db
def test_bulk_delete_viewer_gets_403(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "viewer")
    meeting_id = fixture.meetings["a"].id

    response = client.post(
        reverse("meetings:bulk_delete"),
        {"meeting_ids": [str(meeting_id)]},
    )

    assert response.status_code == 403
    assert Meeting.objects.filter(id=meeting_id).exists()


@pytest.mark.django_db
def test_bulk_delete_empty_selection_warns(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "pm")

    response = client.post(reverse("meetings:bulk_delete"), {})

    assert response.status_code == 302
    assert response.url == reverse("meetings:list")
    assert Meeting.objects.filter(id=fixture.meetings["a"].id).exists()


@pytest.mark.django_db
def test_meetings_list_shows_delete_controls_for_editor(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "pm")
    content = client.get(reverse("meetings:list")).content.decode()

    assert reverse("meetings:bulk_delete") in content
    assert "Delete selected" in content
    assert f'/meetings/{fixture.meetings["a"].id}/delete/' in content
    assert 'title="Delete meeting"' in content


@pytest.mark.django_db
def test_meetings_list_hides_row_delete_for_viewer(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "viewer")
    content = client.get(reverse("meetings:list")).content.decode()

    assert 'title="Delete meeting"' not in content
    # Bulk control stays in the shared export bar; permission is enforced on POST.
    assert "Delete selected" in content
