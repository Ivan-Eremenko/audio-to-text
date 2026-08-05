"""Meeting rename: permissions, validation, sample_id unchanged, UI visibility."""

from __future__ import annotations

import pytest
from django.urls import reverse

from apps.meetings.services import MeetingRenameError, rename_meeting
from tests.test_permission_matrix import build_permission_matrix_fixture, login


@pytest.mark.django_db
def test_rename_meeting_updates_title_keeps_sample_id() -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    original_sample_id = meeting.sample_id

    rename_meeting(meeting, "  New Display Title  ")

    meeting.refresh_from_db()
    assert meeting.title == "New Display Title"
    assert meeting.sample_id == original_sample_id


@pytest.mark.django_db
def test_rename_meeting_rejects_empty_title() -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    original = meeting.title

    with pytest.raises(MeetingRenameError, match="Meeting title is required"):
        rename_meeting(meeting, "   ")

    meeting.refresh_from_db()
    assert meeting.title == original


@pytest.mark.django_db
def test_pm_can_rename_meeting_via_post(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["b"]
    original_sample_id = meeting.sample_id

    login(client, fixture, "pm")
    response = client.post(
        reverse("meetings:rename", args=[meeting.id]),
        {
            "title": "Renamed by PM",
            "next": reverse("meetings:list"),
        },
    )

    assert response.status_code == 302
    assert response.url == reverse("meetings:list")
    meeting.refresh_from_db()
    assert meeting.title == "Renamed by PM"
    assert meeting.sample_id == original_sample_id


@pytest.mark.django_db
def test_rename_defaults_redirect_to_detail(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]

    login(client, fixture, "pm")
    response = client.post(
        reverse("meetings:rename", args=[meeting.id]),
        {"title": "Detail Redirect Title"},
    )

    assert response.status_code == 302
    assert response.url == reverse("meetings:detail", args=[meeting.id])
    meeting.refresh_from_db()
    assert meeting.title == "Detail Redirect Title"


@pytest.mark.django_db
def test_rename_empty_title_errors_without_save(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    original = meeting.title

    login(client, fixture, "pm")
    response = client.post(
        reverse("meetings:rename", args=[meeting.id]),
        {"title": "  ", "next": reverse("meetings:detail", args=[meeting.id])},
    )

    assert response.status_code == 302
    assert response.url == reverse("meetings:detail", args=[meeting.id])
    meeting.refresh_from_db()
    assert meeting.title == original


@pytest.mark.django_db
def test_viewer_cannot_rename_meeting(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "viewer")
    meeting = fixture.meetings["a"]
    original = meeting.title

    response = client.post(
        reverse("meetings:rename", args=[meeting.id]),
        {"title": "Hacked Title"},
    )

    assert response.status_code == 403
    meeting.refresh_from_db()
    assert meeting.title == original


@pytest.mark.django_db
def test_outsider_rename_returns_404(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "outsider")
    meeting = fixture.meetings["a"]
    original = meeting.title

    response = client.post(
        reverse("meetings:rename", args=[meeting.id]),
        {"title": "Outsider Title"},
    )

    assert response.status_code == 404
    meeting.refresh_from_db()
    assert meeting.title == original


@pytest.mark.django_db
def test_meetings_list_shows_rename_for_editor(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "pm")
    content = client.get(reverse("meetings:list")).content.decode()

    assert 'title="Rename meeting"' in content
    assert f'/meetings/{fixture.meetings["a"].id}/rename/' in content
    assert "data-meeting-rename" in content


@pytest.mark.django_db
def test_meetings_list_hides_rename_for_viewer(client) -> None:
    fixture = build_permission_matrix_fixture()
    login(client, fixture, "viewer")
    content = client.get(reverse("meetings:list")).content.decode()

    assert 'title="Rename meeting"' not in content
    assert "data-rename-url=" not in content


@pytest.mark.django_db
def test_meeting_detail_shows_rename_for_editor(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    login(client, fixture, "pm")
    content = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()

    assert 'title="Rename meeting"' in content
    assert f'action="/meetings/{meeting.id}/rename/"' in content
    assert 'name="title"' in content


@pytest.mark.django_db
def test_meeting_detail_hides_rename_for_viewer(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    login(client, fixture, "viewer")
    content = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()

    assert f'action="/meetings/{meeting.id}/rename/"' not in content
    assert 'title="Rename meeting"' not in content
