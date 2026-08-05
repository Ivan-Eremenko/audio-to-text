import pytest
from django.urls import reverse
from django.contrib.auth import get_user_model

from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project, ProjectMembership


def _setup(client, email: str):
    user = get_user_model().objects.create_user(email=email, password="password")
    client.force_login(user)
    project = Project.objects.create(name=f"Project {email}")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    meeting = Meeting.objects.create(
        project=project,
        title=f"Meeting {email}",
        sample_id=email.replace("@", "_"),
    )
    return user, project, meeting


@pytest.mark.django_db
def test_save_identity_with_display_name_only(client) -> None:
    _, _, meeting = _setup(client, "dn-only@example.com")
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
    )

    response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "action": "assign",
            "display_name": "Ivan Petrov",
            "speaker_id": "",
            "project_membership_id": "",
            "user_id": "",
        },
    )

    meeting_speaker.refresh_from_db()
    assert response.status_code == 302
    assert meeting_speaker.is_identified is True
    assert meeting_speaker.speaker is not None
    assert meeting_speaker.speaker.display_name == "Ivan Petrov"

    page = client.get(reverse("meetings:speakers", args=[meeting.id]))
    html = page.content.decode()
    assert "Ivan Petrov" in html
    assert "Identified" in html


@pytest.mark.django_db
def test_rename_existing_project_speaker(client) -> None:
    """Existing speaker + new display name renames the same global Speaker row."""
    _, project, meeting = _setup(client, "dn-rename@example.com")
    darya = Speaker.objects.create(project=project, display_name="Дарья")
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_2",
        speaker=darya,
        is_identified=True,
    )
    speakers_before = Speaker.objects.filter(project=project).count()

    response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "action": "assign",
            "display_name": "Дарья Николаевская",
            "speaker_id": str(darya.id),
            "project_membership_id": "",
            "user_id": "",
        },
    )

    meeting_speaker.refresh_from_db()
    darya.refresh_from_db()
    assert response.status_code == 302
    assert meeting_speaker.speaker_id == darya.id
    assert darya.display_name == "Дарья Николаевская"
    assert Speaker.objects.filter(project=project, display_name="Дарья").count() == 0
    assert Speaker.objects.filter(project=project).count() == speakers_before

    page = client.get(reverse("meetings:speakers", args=[meeting.id]))
    html = page.content.decode()
    assert "Дарья Николаевская" in html
    assert "Renamed speaker" in html or "Identified" in html


@pytest.mark.django_db
def test_rename_conflict_keeps_original_name(client) -> None:
    _, project, meeting = _setup(client, "dn-rename-conflict@example.com")
    darya = Speaker.objects.create(project=project, display_name="Дарья")
    Speaker.objects.create(project=project, display_name="Иван")
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_2",
        speaker=darya,
        is_identified=True,
    )

    response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "action": "assign",
            "display_name": "Иван",
            "speaker_id": str(darya.id),
            "project_membership_id": "",
            "user_id": "",
        },
    )

    meeting_speaker.refresh_from_db()
    darya.refresh_from_db()
    assert response.status_code == 302
    assert darya.display_name == "Дарья"
    assert meeting_speaker.speaker_id == darya.id

    page = client.get(reverse("meetings:speakers", args=[meeting.id]))
    assert "already exists" in page.content.decode()


@pytest.mark.django_db
def test_display_name_with_speaker_id_renames_provisional(client) -> None:
    """speaker_id + display_name renames in place (same Speaker id)."""
    _, project, meeting = _setup(client, "dn-override@example.com")
    provisional = Speaker.objects.create(project=project, display_name="Speaker_1")
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
        speaker=provisional,
        is_identified=False,
    )

    response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "action": "assign",
            "display_name": "Ivan Petrov",
            "speaker_id": str(provisional.id),
            "project_membership_id": "",
            "user_id": "",
        },
    )

    meeting_speaker.refresh_from_db()
    provisional.refresh_from_db()
    assert response.status_code == 302
    assert meeting_speaker.is_identified is True
    assert meeting_speaker.speaker_id == provisional.id
    assert provisional.display_name == "Ivan Petrov"


@pytest.mark.django_db
def test_provisional_speaker_name_shown_while_needs_id(client) -> None:
    _, project, meeting = _setup(client, "dn-provisional@example.com")
    provisional = Speaker.objects.create(project=project, display_name="Speaker_1")
    MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
        speaker=provisional,
        is_identified=False,
    )

    page = client.get(reverse("meetings:speakers", args=[meeting.id]))
    html = page.content.decode()
    assert "Needs ID" in html
    assert "Speaker_1" in html
    assert "Provisional" in html


@pytest.mark.django_db
def test_speakers_page_prefills_display_name_for_identified(client) -> None:
    """Identified rows expose rename UX: prefilled input + data-display-name on options."""
    _, project, meeting = _setup(client, "dn-prefill@example.com")
    speaker = Speaker.objects.create(project=project, display_name="Анастасия закупки")
    MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_3",
        speaker=speaker,
        is_identified=True,
    )

    page = client.get(reverse("meetings:speakers", args=[meeting.id]))
    html = page.content.decode()
    assert 'data-display-name="Анастасия закупки"' in html
    assert 'name="display_name"' in html
    assert 'value="Анастасия закупки"' in html
    assert "Name (rename if speaker selected)" in html
    assert "Select an existing speaker and edit the name" in html
    assert "data-speaker-id-select" in html
