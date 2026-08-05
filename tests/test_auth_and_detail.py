import pytest
from django.urls import reverse
from django.contrib.auth import get_user_model
from apps.analysis.models import (
    EntityCategory,
    EntityMention,
    EntityMentionEvent,
)
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project, ProjectMembership, ProjectMemberRole
from tests.test_web_ui import _mention

User = get_user_model()

@pytest.mark.django_db
def test_anonymous_redirected_to_login(client):
    url = reverse("meetings:list")
    response = client.get(url)
    assert response.status_code == 302
    assert response.url.startswith(reverse("login"))

@pytest.mark.django_db
def test_login_with_email(client):
    email = "test@example.com"
    password = "password123"
    User.objects.create_user(email=email, password=password)
    
    login_url = reverse("login")
    response = client.post(login_url, {"username": email, "password": password})
    assert response.status_code == 302
    assert response.url == reverse("meetings:list")
    
    response = client.get(reverse("meetings:list"))
    assert response.status_code == 200

@pytest.mark.django_db
def test_change_rejects_invalid_category(client):
    user = User.objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    
    original_mention_text = mention.mention_text
    url = reverse("analysis:mention_action", args=[mention.id, "change"])
    response = client.post(url, {
        "category": "INVALID_CATEGORY",
        "mention_text": "new text",
        "normalized_text": "Canonical name",
    })
    
    mention.refresh_from_db()
    assert mention.category != "INVALID_CATEGORY"
    # Invalid category is skipped; mention_text is never writable via change.
    assert mention.mention_text == original_mention_text
    assert mention.normalized_text == "Canonical name" 

@pytest.mark.django_db
def test_event_records_actor_user(client):
    user = User.objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    
    url = reverse("analysis:mention_action", args=[mention.id, "approve"])
    client.post(url)
    
    event = EntityMentionEvent.objects.filter(mention=mention).first()
    assert event.actor_user == user

@pytest.mark.django_db
def test_meeting_detail_shows_event_history(client):
    user = User.objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    
    # Create an event
    url = reverse("analysis:mention_action", args=[mention.id, "approve"])
    client.post(url)
    
    detail_url = reverse("meetings:detail", args=[mention.meeting.id])
    response = client.get(detail_url)
    
    assert response.status_code == 200
    content = response.content.decode()
    assert "Approved" in content
    assert user.email in content

@pytest.mark.django_db
def test_review_queue_meeting_filter(client):
    user = User.objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    
    mention1 = _mention()
    mention1.mention_text = "unique_mention_1"
    mention1.save()
    
    mention2 = _mention() # This creates a new meeting in _mention()
    mention2.mention_text = "unique_mention_2"
    mention2.save()
    
    url = reverse("analysis:review_queue")
    
    # Filter by first meeting
    response = client.get(f"{url}?meeting={mention1.meeting.id}")
    content = response.content.decode()
    assert "unique_mention_1" in content
    assert "unique_mention_2" not in content


@pytest.mark.django_db
def test_project_outsider_cannot_view_or_review_meeting(client):
    owner = User.objects.create_user(email="owner@example.com", password="password")
    outsider = User.objects.create_user(email="outsider@example.com", password="password")
    client.force_login(owner)
    mention = _mention()

    client.force_login(outsider)
    list_response = client.get(reverse("meetings:list"))
    assert mention.meeting.title not in list_response.content.decode()

    detail_response = client.get(reverse("meetings:detail", args=[mention.meeting.id]))
    assert detail_response.status_code == 404

    review_response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "approve"]),
    )
    assert review_response.status_code == 403


@pytest.mark.django_db
def test_viewer_only_sees_participated_meetings(client):
    viewer = User.objects.create_user(email="viewer@example.com", password="password")
    project = Project.objects.create(name="Viewer Scope")
    role = ProjectMemberRole.objects.get(project=project, code="viewer")
    membership = ProjectMembership.objects.create(project=project, user=viewer, role=role)
    visible = Meeting.objects.create(project=project, title="Visible meeting")
    hidden = Meeting.objects.create(project=project, title="Hidden meeting")
    MeetingSpeaker.objects.create(
        meeting=visible,
        local_label="Speaker_1",
        project_membership=membership,
    )

    client.force_login(viewer)
    list_response = client.get(reverse("meetings:list"))
    hidden_response = client.get(reverse("meetings:detail", args=[hidden.id]))

    content = list_response.content.decode()
    assert "Visible meeting" in content
    assert "Hidden meeting" not in content
    assert hidden_response.status_code == 404


@pytest.mark.django_db
def test_analyst_cannot_review_unassigned_meeting(client):
    analyst = User.objects.create_user(email="analyst@example.com", password="password")
    project = Project.objects.create(name="Analyst Scope")
    role = ProjectMemberRole.objects.get(project=project, code="analyst")
    ProjectMembership.objects.create(project=project, user=analyst, role=role)
    mention = _mention()
    mention.meeting.project = project
    mention.meeting.save(update_fields=["project"])

    client.force_login(analyst)
    response = client.post(reverse("analysis:mention_action", args=[mention.id, "approve"]))

    assert response.status_code == 403


@pytest.mark.django_db
def test_speaker_assignment_user_list_is_project_scoped(client):
    member = User.objects.create_user(email="member@example.com", password="password")
    outsider = User.objects.create_user(email="leaked@example.com", password="password")
    meeting = _mention().meeting
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=member,
        defaults={"is_project_manager": True, "display_name": member.email},
    )

    client.force_login(member)
    response = client.get(reverse("meetings:speakers", args=[meeting.id]))

    content = response.content.decode()
    assert "member@example.com" in content
    assert outsider.email not in content
