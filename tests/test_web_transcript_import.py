"""Focused tests for web Telemost transcript TXT import."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.urls import reverse

from apps.analysis.models import EntityCategory, EntityMention, MeetingAnalysisState
from apps.diarization.models import (
    DiarizationRun,
    SpeakerTurn,
    SpeakerTurnSegment,
    TranscriptSegment,
)
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project
from apps.projects.permissions import (
    can_import_meeting_to_project,
    get_importable_projects,
)
from tests.test_permission_matrix import build_permission_matrix_fixture

User = get_user_model()
SAMPLE_PATH = Path("tests/fixtures/telemost_standup_bi.txt")
EXPECTED_SPEAKERS = {
    "Евгения Бедило",
    "Артем Морозов",
    "Владимир И. (голос 1)",
    "Ирина Федорова",
}


def _upload_url() -> str:
    return reverse("core:upload_meeting")


def _login(client, user) -> None:
    client.force_login(user)


def _sample_upload(
    *,
    name: str = "telemost_standup_bi.txt",
    content: bytes | None = None,
) -> SimpleUploadedFile:
    raw = content if content is not None else SAMPLE_PATH.read_bytes()
    return SimpleUploadedFile(name, raw, content_type="text/plain")


def _graph_counts(meeting: Meeting) -> dict[str, int]:
    return {
        "speakers": Speaker.objects.filter(project=meeting.project).count(),
        "meeting_speakers": MeetingSpeaker.objects.filter(meeting=meeting).count(),
        "diarization_runs": DiarizationRun.objects.filter(meeting=meeting).count(),
        "segments": TranscriptSegment.objects.filter(meeting=meeting).count(),
        "turns": SpeakerTurn.objects.filter(meeting=meeting).count(),
        "turn_segments": SpeakerTurnSegment.objects.filter(
            speaker_turn__meeting=meeting
        ).count(),
    }


@pytest.mark.django_db
def test_can_import_meeting_to_project_roles() -> None:
    fixture = build_permission_matrix_fixture()
    project = fixture.project
    other = fixture.other_project

    assert can_import_meeting_to_project(fixture.users["staff"], project) is True
    assert can_import_meeting_to_project(fixture.users["pm"], project) is True
    assert can_import_meeting_to_project(fixture.users["analyst"], project) is True
    assert can_import_meeting_to_project(fixture.users["viewer_full"], project) is False
    assert can_import_meeting_to_project(fixture.users["viewer"], project) is False
    assert can_import_meeting_to_project(fixture.users["empty_role"], project) is False
    assert can_import_meeting_to_project(fixture.users["outsider"], project) is False
    assert can_import_meeting_to_project(fixture.users["pm"], other) is False

    assert set(get_importable_projects(fixture.users["pm"]).values_list("id", flat=True)) == {
        project.id
    }
    assert set(
        get_importable_projects(fixture.users["analyst"]).values_list("id", flat=True)
    ) == {project.id}
    assert not get_importable_projects(fixture.users["viewer"]).exists()
    assert not get_importable_projects(fixture.users["outsider"]).exists()


@pytest.mark.django_db
def test_anonymous_redirects_from_upload(client) -> None:
    response = client.get(_upload_url())
    assert response.status_code == 302
    assert "/login/" in response.url


@pytest.mark.django_db
def test_authenticated_user_can_create_project_from_upload(client) -> None:
    from apps.projects.models import ProjectMembership

    user = User.objects.create_user(email="new-pm@example.com", password="password")
    _login(client, user)

    get_response = client.get(_upload_url())
    assert get_response.status_code == 200
    html = get_response.content.decode()
    assert 'data-create-project-modal' in html
    assert 'data-create-project-open' in html
    assert 'name="create_project"' in html
    assert "You have no importable projects yet" in html
    assert "Create one above" not in html

    response = client.post(
        _upload_url(),
        {
            "create_project": "1",
            "name": "SocPharma",
            "description": "Pharmacy category initiative",
        },
    )
    assert response.status_code == 302
    assert response.url.startswith(_upload_url())
    assert "project=" in response.url

    project = Project.objects.get(name="SocPharma")
    membership = ProjectMembership.objects.get(project=project, user=user)
    assert membership.is_project_manager is True
    assert membership.role is not None
    assert membership.role.code == "project_manager"
    assert can_import_meeting_to_project(user, project) is True
    assert project.id in get_importable_projects(user).values_list("id", flat=True)

    follow = client.get(response.url)
    assert follow.status_code == 200
    follow_html = follow.content.decode()
    assert "SocPharma" in follow_html
    assert "Import Telemost transcript" in follow_html
    assert f'value="{project.id}"' in follow_html or str(project.id) in follow_html
    assert 'data-create-project-modal' in follow_html
    assert 'name="create_project"' in follow_html


@pytest.mark.django_db
def test_create_project_requires_name(client) -> None:
    user = User.objects.create_user(email="noname@example.com", password="password")
    _login(client, user)

    before = Project.objects.count()
    response = client.post(
        _upload_url(),
        {"create_project": "1", "name": "   ", "description": ""},
    )
    assert response.status_code == 200
    assert Project.objects.count() == before
    html = response.content.decode()
    assert "required" in html.lower()
    match = re.search(r"<div[^>]*data-create-project-modal[^>]*>", html)
    assert match is not None
    assert "hidden" not in match.group(0)


@pytest.mark.django_db
def test_project_manager_sees_form_and_imports_sample(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["pm"])

    get_response = client.get(_upload_url())
    assert get_response.status_code == 200
    content = get_response.content.decode()
    assert "Web upload is not connected yet" not in content
    assert 'enctype="multipart/form-data"' in content
    assert 'type="file"' in content
    assert "Import Telemost transcript" in content
    assert "Telemost transcript" in content
    assert 'accept=".txt,text/plain"' in content
    assert "Upload audio" in content
    assert 'name="audio"' in content
    assert 'name="upload_audio"' in content
    assert "Run NER" in content or "pending" in content

    before = Meeting.objects.filter(project=fixture.project).count()
    response = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.get(
        project=fixture.project, sample_id="telemost_standup_bi"
    )
    assert response.url == reverse("meetings:detail", args=[meeting.id])
    assert Meeting.objects.filter(project=fixture.project).count() == before + 1
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    counts = _graph_counts(meeting)
    assert counts["segments"] > 0
    assert counts["turns"] > 0
    assert counts["meeting_speakers"] == 4
    labels = set(
        MeetingSpeaker.objects.filter(meeting=meeting).values_list(
            "local_label", flat=True
        )
    )
    assert labels == EXPECTED_SPEAKERS
    speakers = Speaker.objects.filter(
        project=fixture.project, display_name__in=EXPECTED_SPEAKERS
    )
    assert speakers.count() == 4
    assert all(s.speaker_type == "human" for s in speakers)
    assert meeting.telemost_txt_path
    assert Path(meeting.telemost_txt_path).exists()
    assert meeting.meeting_date is not None
    assert meeting.meeting_date.isoformat() == "2026-07-29"
    assert DiarizationRun.objects.filter(meeting=meeting, mode="telemost_import").exists()


@pytest.mark.django_db
def test_analyst_can_import_into_project(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["analyst"])

    response = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
            "meeting_title": "Analyst Import Meeting",
            "sample_id": "analyst_web_import",
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.get(sample_id="analyst_web_import")
    assert meeting.project_id == fixture.project.id
    assert meeting.title == "Analyst Import Meeting"
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING


@pytest.mark.django_db
@pytest.mark.parametrize("role_key", ["viewer", "viewer_full", "empty_role"])
def test_readonly_roles_cannot_import(client, role_key) -> None:
    fixture = build_permission_matrix_fixture()
    user = fixture.users[role_key]
    _login(client, user)

    get_response = client.get(_upload_url())
    assert get_response.status_code == 200
    content = get_response.content.decode()
    assert "no importable projects" in content.lower()
    assert 'name="import_transcript"' not in content
    assert 'data-create-project-modal' in content
    assert 'data-create-project-open' in content
    assert 'name="create_project"' in content
    assert "Create project" in content

    before = Meeting.objects.count()
    post_response = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
        },
    )
    assert post_response.status_code == 200
    assert Meeting.objects.count() == before
    body = post_response.content.decode()
    assert "Select a valid choice" in body or "permission" in body.lower() or "importable" in body.lower()


@pytest.mark.django_db
def test_outsider_cannot_import_via_forged_post(client) -> None:
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["outsider"])

    before = Meeting.objects.count()
    response = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
        },
    )
    assert response.status_code == 200
    assert Meeting.objects.count() == before
    assert can_import_meeting_to_project(fixture.users["outsider"], fixture.project) is False


@pytest.mark.django_db
def test_title_and_sample_overrides_honored(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["pm"])

    response = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
            "meeting_title": "Custom Web Title",
            "sample_id": "custom_web_sample",
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.get(sample_id="custom_web_sample")
    assert meeting.title == "Custom Web Title"
    assert meeting.project_id == fixture.project.id


@pytest.mark.django_db
def test_reimport_blocked_without_force_shows_form_error(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["pm"])

    first = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
            "meeting_title": "Reimport Block Meeting",
            "sample_id": "reimport_block_web",
        },
    )
    assert first.status_code == 302
    meeting = Meeting.objects.get(sample_id="reimport_block_web")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )

    second = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
            "meeting_title": "Reimport Block Meeting",
            "sample_id": "reimport_block_web",
        },
    )
    assert second.status_code == 200
    body = second.content.decode()
    assert "re-import" in body.lower() or "force" in body.lower()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    assert EntityMention.objects.filter(meeting=meeting).count() == 1


@pytest.mark.django_db
def test_force_reimport_marks_mentions_stale(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["pm"])

    first = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
            "meeting_title": "Force Reimport Meeting",
            "sample_id": "force_reimport_web",
        },
    )
    assert first.status_code == 302
    meeting = Meeting.objects.get(sample_id="force_reimport_web")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    mention = EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )
    old_segment_ids = set(
        TranscriptSegment.objects.filter(meeting=meeting).values_list("id", flat=True)
    )

    second = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": _sample_upload(),
            "meeting_title": "Force Reimport Meeting",
            "sample_id": "force_reimport_web",
            "force": "on",
        },
    )
    assert second.status_code == 302
    mention.refresh_from_db()
    meeting.refresh_from_db()
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.REJECTED
    assert mention.needs_human_review is False
    assert mention.raw_payload.get("reimport_stale") is True
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    new_segment_ids = set(
        TranscriptSegment.objects.filter(meeting=meeting).values_list("id", flat=True)
    )
    assert new_segment_ids
    assert old_segment_ids.isdisjoint(new_segment_ids)
    assert meeting.telemost_txt_path
    assert Path(meeting.telemost_txt_path).exists()


@pytest.mark.django_db
def test_invalid_txt_creates_no_meeting(client) -> None:
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["pm"])
    before = Meeting.objects.count()

    bad_txt = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": SimpleUploadedFile(
                "bad.txt",
                b"not a telemost transcript at all",
                content_type="text/plain",
            ),
        },
    )
    assert bad_txt.status_code == 200
    body = bad_txt.content.decode()
    assert "No Telemost segments" in body or "segments" in body.lower()
    assert Meeting.objects.count() == before

    wrong_ext = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.project.id),
            "transcript_file": SimpleUploadedFile(
                "bad.json",
                b'{"hello": "world"}',
                content_type="application/json",
            ),
        },
    )
    assert wrong_ext.status_code == 200
    assert ".txt" in wrong_ext.content.decode().lower() or "telemost" in wrong_ext.content.decode().lower()
    assert Meeting.objects.count() == before


@pytest.mark.django_db
def test_staff_can_import_into_any_project(client, settings, tmp_path) -> None:
    settings.MEDIA_ROOT = tmp_path / "media"
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["staff"])

    response = client.post(
        _upload_url(),
        {
            "import_transcript": "1",
            "project": str(fixture.other_project.id),
            "transcript_file": _sample_upload(),
            "meeting_title": "Staff Other Project",
            "sample_id": "staff_other_import",
        },
    )
    assert response.status_code == 302
    meeting = Meeting.objects.get(sample_id="staff_other_import")
    assert meeting.project_id == fixture.other_project.id
