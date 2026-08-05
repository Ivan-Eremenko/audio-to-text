import pytest
from django.urls import reverse
from django.contrib.auth import get_user_model

from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project, ProjectMembership


def _setup(client, email: str):
    user = get_user_model().objects.create_user(email=email, password="password")
    client.force_login(user)
    project = Project.objects.create(name=f"Project {email}")
    membership = ProjectMembership.objects.create(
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
    return user, project, meeting, membership


@pytest.mark.django_db
def test_clear_project_member_and_link_user_keeps_identity(client) -> None:
    user, project, meeting, membership = _setup(client, "clear-links@example.com")
    speaker = Speaker.objects.create(
        project=project,
        display_name="Linked Speaker",
        user=user,
    )
    membership.speaker = speaker
    membership.save(update_fields=["speaker"])
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
        speaker=speaker,
        project_membership=membership,
        is_identified=True,
    )

    response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "action": "assign",
            "speaker_id": str(speaker.id),
            "display_name": speaker.display_name,
            "project_membership_id": "",
            "user_id": "",
        },
    )

    meeting_speaker.refresh_from_db()
    speaker.refresh_from_db()
    membership.refresh_from_db()
    assert response.status_code == 302
    assert meeting_speaker.is_identified is True
    assert meeting_speaker.speaker_id == speaker.id
    assert meeting_speaker.project_membership is None
    assert speaker.user is None
    assert membership.speaker is None


@pytest.mark.django_db
def test_change_project_member_and_link_user(client) -> None:
    user, project, meeting, membership = _setup(client, "change-links@example.com")
    other = get_user_model().objects.create_user(
        email="other-link@example.com",
        password="password",
    )
    other_membership = ProjectMembership.objects.create(
        project=project,
        user=other,
        display_name=other.email,
    )
    speaker = Speaker.objects.create(
        project=project,
        display_name="Swap Speaker",
        user=user,
    )
    membership.speaker = speaker
    membership.save(update_fields=["speaker"])
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
        speaker=speaker,
        project_membership=membership,
        is_identified=True,
    )

    response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "action": "assign",
            "speaker_id": str(speaker.id),
            "display_name": speaker.display_name,
            "project_membership_id": str(other_membership.id),
            "user_id": str(other.id),
        },
    )

    meeting_speaker.refresh_from_db()
    speaker.refresh_from_db()
    other_membership.refresh_from_db()
    assert response.status_code == 302
    assert meeting_speaker.speaker_id == speaker.id
    assert meeting_speaker.project_membership_id == other_membership.id
    assert speaker.user_id == other.id
    assert other_membership.speaker_id == speaker.id


@pytest.mark.django_db
def test_empty_membership_with_user_id_resolves_via_user(client) -> None:
    """Empty project_membership_id still resolves membership from selected user_id."""
    user, project, meeting, membership = _setup(client, "mem-via-user@example.com")
    speaker = Speaker.objects.create(
        project=project,
        display_name="Via User Speaker",
    )
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
        speaker=speaker,
        is_identified=True,
    )

    response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "action": "assign",
            "speaker_id": str(speaker.id),
            "display_name": speaker.display_name,
            "project_membership_id": "",
            "user_id": str(user.id),
        },
    )

    meeting_speaker.refresh_from_db()
    speaker.refresh_from_db()
    membership.refresh_from_db()
    assert response.status_code == 302
    assert meeting_speaker.project_membership_id == membership.id
    assert speaker.user_id == user.id
    assert membership.speaker_id == speaker.id


@pytest.mark.django_db
def test_speakers_page_documents_clear_links_hint(client) -> None:
    _, _, meeting, _ = _setup(client, "clear-hint@example.com")
    MeetingSpeaker.objects.create(meeting=meeting, local_label="Speaker_1")

    page = client.get(reverse("meetings:speakers", args=[meeting.id]))
    html = page.content.decode()
    assert page.status_code == 200
    assert "Empty Project member / Link user + Save removes those links" in html
