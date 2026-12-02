from __future__ import annotations

from dataclasses import dataclass

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from apps.analysis.models import EntityCategory, EntityDictionary, EntityMention
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project, ProjectMembership, ProjectMemberRole


User = get_user_model()


@dataclass(frozen=True)
class PermissionMatrixFixture:
    project: Project
    other_project: Project
    users: dict[str, object]
    memberships: dict[str, ProjectMembership]
    roles: dict[str, ProjectMemberRole]
    meetings: dict[str, Meeting]
    meeting_speakers: dict[str, MeetingSpeaker]
    entities: dict[str, EntityDictionary]
    mentions: dict[str, EntityMention]


def build_permission_matrix_fixture() -> PermissionMatrixFixture:
    project = Project.objects.create(name="Matrix Project")
    other_project = Project.objects.create(name="Other Matrix Project")
    roles = {
        code: ProjectMemberRole.objects.get(project=project, code=code)
        for code in ("project_manager", "analyst", "viewer_full", "viewer")
    }

    users = {
        "pm": User.objects.create_user(email="matrix-pm@example.test", password="password"),
        "analyst": User.objects.create_user(email="matrix-analyst@example.test", password="password"),
        "viewer_full": User.objects.create_user(email="matrix-viewer-full@example.test", password="password"),
        "viewer": User.objects.create_user(email="matrix-viewer@example.test", password="password"),
        "outsider": User.objects.create_user(email="matrix-outsider@example.test", password="password"),
        "staff": User.objects.create_user(
            email="matrix-staff@example.test",
            password="password",
            is_staff=True,
        ),
        "empty_role": User.objects.create_user(email="matrix-empty-role@example.test", password="password"),
    }

    memberships = {
        "pm": ProjectMembership.objects.create(
            project=project,
            user=users["pm"],
            role=roles["project_manager"],
            is_project_manager=True,
            display_name="Project Manager",
        ),
        "analyst": ProjectMembership.objects.create(
            project=project,
            user=users["analyst"],
            role=roles["analyst"],
            display_name="Analyst A",
        ),
        "viewer_full": ProjectMembership.objects.create(
            project=project,
            user=users["viewer_full"],
            role=roles["viewer_full"],
            display_name="Viewer Full",
        ),
        "viewer": ProjectMembership.objects.create(
            project=project,
            user=users["viewer"],
            role=roles["viewer"],
            display_name="Viewer A",
        ),
        "empty_role": ProjectMembership.objects.create(
            project=project,
            user=users["empty_role"],
            role=None,
            display_name="Empty Role",
        ),
    }

    meeting_a = Meeting.objects.create(
        project=project,
        organizer_membership=memberships["pm"],
        title="Matrix Meeting A",
        sample_id="matrix_a",
        duration_s=60,
    )
    meeting_b = Meeting.objects.create(
        project=project,
        organizer_membership=memberships["pm"],
        title="Matrix Meeting B",
        sample_id="matrix_b",
        duration_s=60,
    )
    other_meeting = Meeting.objects.create(
        project=other_project,
        title="Other Matrix Meeting",
        sample_id="matrix_other",
        duration_s=60,
    )

    project_entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Matrix Project Entity",
        category=EntityCategory.SYSTEM,
        aliases=["matrix-project"],
    )
    global_entity = EntityDictionary.objects.create(
        project=None,
        canonical_name="Matrix Global Entity",
        category=EntityCategory.ROLE,
        aliases=["matrix-global"],
    )
    other_entity = EntityDictionary.objects.create(
        project=other_project,
        canonical_name="Matrix Other Entity",
        category=EntityCategory.DOCUMENT,
    )

    project_speaker = Speaker.objects.create(project=project, display_name="Known Matrix Speaker")
    speaker_a_viewer = MeetingSpeaker.objects.create(
        meeting=meeting_a,
        local_label="Speaker_A_Viewer",
        project_membership=memberships["viewer"],
        is_identified=True,
    )
    speaker_a_analyst = MeetingSpeaker.objects.create(
        meeting=meeting_a,
        local_label="Speaker_A_Analyst",
        project_membership=memberships["analyst"],
        is_identified=True,
    )
    speaker_a_unidentified = MeetingSpeaker.objects.create(
        meeting=meeting_a,
        local_label="Speaker_A_Unidentified",
    )
    speaker_b_known = MeetingSpeaker.objects.create(
        meeting=meeting_b,
        local_label="Speaker_B_Known",
        speaker=project_speaker,
        is_identified=True,
    )
    speaker_b_unidentified = MeetingSpeaker.objects.create(
        meeting=meeting_b,
        local_label="Speaker_B_Unidentified",
    )
    other_speaker = MeetingSpeaker.objects.create(
        meeting=other_meeting,
        local_label="Speaker_Other",
    )

    turn_a = SpeakerTurn.objects.create(
        meeting=meeting_a,
        meeting_speaker=speaker_a_viewer,
        source_turn_id="matrix_turn_a",
        start_s=0,
        end_s=10,
        text="Matrix Meeting A mentions project and global entities.",
    )
    turn_b = SpeakerTurn.objects.create(
        meeting=meeting_b,
        meeting_speaker=speaker_b_known,
        source_turn_id="matrix_turn_b",
        start_s=0,
        end_s=10,
        text="Matrix Meeting B mentions project and global entities.",
    )
    other_turn = SpeakerTurn.objects.create(
        meeting=other_meeting,
        meeting_speaker=other_speaker,
        source_turn_id="matrix_turn_other",
        start_s=0,
        end_s=10,
        text="Other Matrix Meeting mentions a separate entity.",
    )

    mentions = {
        "a_review": EntityMention.objects.create(
            meeting=meeting_a,
            meeting_speaker=speaker_a_viewer,
            speaker_turn=turn_a,
            entity=project_entity,
            mention_text="Matrix A review mention",
            normalized_text="Matrix Project Entity",
            category=EntityCategory.SYSTEM,
            pipeline_version="matrix-v1",
            confidence=0.5,
            needs_human_review=True,
            context_evidence="Matrix A evidence",
        ),
        "b_review": EntityMention.objects.create(
            meeting=meeting_b,
            meeting_speaker=speaker_b_known,
            speaker_turn=turn_b,
            entity=project_entity,
            mention_text="Matrix B review mention",
            normalized_text="Matrix Project Entity",
            category=EntityCategory.SYSTEM,
            pipeline_version="matrix-v1",
            confidence=0.5,
            needs_human_review=True,
            context_evidence="Matrix B evidence",
        ),
        "a_approved": EntityMention.objects.create(
            meeting=meeting_a,
            meeting_speaker=speaker_a_viewer,
            speaker_turn=turn_a,
            entity=global_entity,
            mention_text="Matrix A approved mention",
            normalized_text="Matrix Global Entity",
            category=EntityCategory.ROLE,
            pipeline_version="matrix-v1",
            confidence=0.9,
            needs_human_review=False,
            adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
        ),
        "b_approved": EntityMention.objects.create(
            meeting=meeting_b,
            meeting_speaker=speaker_b_known,
            speaker_turn=turn_b,
            entity=global_entity,
            mention_text="Matrix B approved mention",
            normalized_text="Matrix Global Entity",
            category=EntityCategory.ROLE,
            pipeline_version="matrix-v1",
            confidence=0.9,
            needs_human_review=False,
            adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
        ),
        "other_review": EntityMention.objects.create(
            meeting=other_meeting,
            meeting_speaker=other_speaker,
            speaker_turn=other_turn,
            entity=other_entity,
            mention_text="Matrix other review mention",
            normalized_text="Matrix Other Entity",
            category=EntityCategory.DOCUMENT,
            needs_human_review=True,
        ),
    }

    return PermissionMatrixFixture(
        project=project,
        other_project=other_project,
        users=users,
        memberships=memberships,
        roles=roles,
        meetings={"a": meeting_a, "b": meeting_b, "other": other_meeting},
        meeting_speakers={
            "a_viewer": speaker_a_viewer,
            "a_analyst": speaker_a_analyst,
            "a_unidentified": speaker_a_unidentified,
            "b_known": speaker_b_known,
            "b_unidentified": speaker_b_unidentified,
            "other": other_speaker,
        },
        entities={
            "project": project_entity,
            "global": global_entity,
            "other": other_entity,
        },
        mentions=mentions,
    )


@pytest.fixture
def matrix() -> PermissionMatrixFixture:
    return build_permission_matrix_fixture()


def login(client, matrix: PermissionMatrixFixture, actor: str) -> None:
    client.force_login(matrix.users[actor])


def assert_contains_meetings(content: str, *, a: bool, b: bool) -> None:
    assert ("Matrix Meeting A" in content) is a
    assert ("Matrix Meeting B" in content) is b


def speaker_assign_payload(matrix: PermissionMatrixFixture, speaker_key: str) -> dict[str, str]:
    return {
        "meeting_speaker_id": str(matrix.meeting_speakers[speaker_key].id),
        "display_name": f"Assigned {speaker_key}",
    }


@pytest.mark.django_db
def test_anonymous_users_are_redirected_from_protected_permission_surfaces(client, matrix):
    urls = [
        reverse("meetings:list"),
        reverse("meetings:detail", args=[matrix.meetings["a"].id]),
        reverse("meetings:speakers", args=[matrix.meetings["a"].id]),
        reverse("analysis:review_queue"),
        reverse("analysis:entity_dictionary"),
        reverse("meetings:export", args=[matrix.meetings["a"].id]),
        reverse("meetings:bulk_export"),
        reverse("projects:team", args=[matrix.project.id]),
        reverse("projects:analytics", args=[matrix.project.id]),
        reverse("projects:analytics_index"),
    ]

    for url in urls:
        response = client.get(url)
        assert response.status_code == 302
        assert response.url.startswith(reverse("login"))


@pytest.mark.django_db
def test_outsider_sees_no_project_meetings_and_cannot_address_project_data(client, matrix):
    login(client, matrix, "outsider")

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    assert_contains_meetings(list_response.content.decode(), a=False, b=False)

    assert client.get(reverse("meetings:detail", args=[matrix.meetings["a"].id])).status_code == 404
    assert client.get(reverse("meetings:export", args=[matrix.meetings["a"].id])).status_code == 404
    assert client.get(reverse("meetings:speakers", args=[matrix.meetings["a"].id])).status_code == 404
    assert client.get(
        reverse("analysis:meeting_context_job_status", args=[matrix.meetings["a"].id])
    ).status_code == 404
    assert client.get(
        reverse("analysis:meeting_context_panel", args=[matrix.meetings["a"].id])
    ).status_code == 404
    assert client.get(
        reverse("analysis:export_meeting_context", args=[matrix.meetings["a"].id])
    ).status_code == 404
    assert client.post(
        reverse("analysis:start_meeting_context_job", args=[matrix.meetings["a"].id]),
        {"model_id": "ready-model"},
    ).status_code == 404
    assert client.post(
        reverse("analysis:delete_meeting_context", args=[matrix.meetings["a"].id]),
    ).status_code == 404
    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["a_review"].id, "approve"]),
    ).status_code == 403
    assert client.post(
        reverse("meetings:bulk_export"),
        {"meeting_ids": [str(matrix.meetings["a"].id)], "format": "jsonl", "scope": "approved"},
    ).status_code == 403


@pytest.mark.django_db
def test_viewer_scope_export_and_mutation_denials(client, matrix):
    login(client, matrix, "viewer")

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    assert_contains_meetings(list_response.content.decode(), a=True, b=False)
    assert client.get(reverse("meetings:detail", args=[matrix.meetings["a"].id])).status_code == 200
    assert client.get(reverse("meetings:detail", args=[matrix.meetings["b"].id])).status_code == 404
    assert client.get(reverse("meetings:export", args=[matrix.meetings["a"].id])).status_code == 200
    assert client.get(reverse("meetings:export", args=[matrix.meetings["b"].id])).status_code == 404

    assert client.post(
        reverse("meetings:speakers", args=[matrix.meetings["a"].id]),
        speaker_assign_payload(matrix, "a_unidentified"),
    ).status_code == 403
    assert client.get(reverse("analysis:inline_editor", args=[matrix.meetings["a"].id])).status_code == 403
    assert client.post(reverse("analysis:mark_all_reviewed", args=[matrix.meetings["a"].id])).status_code == 403
    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["a_review"].id, "approve"]),
    ).status_code == 403
    assert client.get(
        reverse("analysis:meeting_context_job_status", args=[matrix.meetings["a"].id])
    ).status_code == 200
    assert client.get(
        reverse("analysis:meeting_context_panel", args=[matrix.meetings["a"].id])
    ).status_code == 200
    assert client.get(
        reverse("analysis:export_meeting_context", args=[matrix.meetings["a"].id])
    ).status_code == 404
    assert client.post(
        reverse("analysis:start_meeting_context_job", args=[matrix.meetings["a"].id]),
        {"model_id": "ready-model"},
    ).status_code == 403
    assert client.post(
        reverse("analysis:delete_meeting_context", args=[matrix.meetings["a"].id]),
    ).status_code == 403


@pytest.mark.django_db
def test_viewer_full_sees_all_project_meetings_but_cannot_mutate(client, matrix):
    login(client, matrix, "viewer_full")

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    assert_contains_meetings(list_response.content.decode(), a=True, b=True)
    assert client.get(reverse("meetings:export", args=[matrix.meetings["a"].id])).status_code == 200
    assert client.get(reverse("meetings:export", args=[matrix.meetings["b"].id])).status_code == 200
    assert client.post(
        reverse("meetings:speakers", args=[matrix.meetings["a"].id]),
        speaker_assign_payload(matrix, "a_unidentified"),
    ).status_code == 403
    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["a_review"].id, "approve"]),
    ).status_code == 403


@pytest.mark.django_db
def test_analyst_can_edit_participated_meeting_only_and_sees_readonly_review_rows(client, matrix):
    login(client, matrix, "analyst")

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    assert_contains_meetings(list_response.content.decode(), a=True, b=True)
    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["a_review"].id, "approve"]),
    ).status_code == 302
    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["b_review"].id, "approve"]),
    ).status_code == 403
    assert client.post(
        reverse("meetings:speakers", args=[matrix.meetings["a"].id]),
        speaker_assign_payload(matrix, "a_unidentified"),
    ).status_code == 302
    assert client.post(
        reverse("meetings:speakers", args=[matrix.meetings["b"].id]),
        speaker_assign_payload(matrix, "b_unidentified"),
    ).status_code == 403

    review_response = client.get(reverse("analysis:review_queue"), {"scope": "all"})
    assert review_response.status_code == 200
    content = review_response.content.decode()
    assert "Matrix B review mention" in content
    assert "Read only" in content


@pytest.mark.django_db
def test_project_manager_can_use_full_project_permission_surface(client, matrix):
    login(client, matrix, "pm")

    for meeting in (matrix.meetings["a"], matrix.meetings["b"]):
        assert client.get(reverse("meetings:detail", args=[meeting.id])).status_code == 200
        assert client.get(reverse("meetings:export", args=[meeting.id])).status_code == 200

    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["a_review"].id, "approve"]),
    ).status_code == 302
    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["b_review"].id, "approve"]),
    ).status_code == 302
    assert client.post(
        reverse("meetings:speakers", args=[matrix.meetings["b"].id]),
        speaker_assign_payload(matrix, "b_unidentified"),
    ).status_code == 302
    assert client.post(
        reverse("meetings:trigger_analytics", args=[matrix.meetings["a"].id]),
        {"action": "summaries"},
    ).status_code == 302


@pytest.mark.django_db
def test_staff_can_access_cross_project_meetings_dictionary_and_review(client, matrix):
    login(client, matrix, "staff")

    list_content = client.get(reverse("meetings:list")).content.decode()
    assert "Matrix Meeting A" in list_content
    assert "Other Matrix Meeting" in list_content
    dictionary_content = client.get(reverse("analysis:entity_dictionary")).content.decode()
    assert "Matrix Project Entity" in dictionary_content
    assert "Matrix Other Entity" in dictionary_content
    assert client.get(reverse("meetings:detail", args=[matrix.meetings["other"].id])).status_code == 200
    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["other_review"].id, "approve"]),
    ).status_code == 302


@pytest.mark.django_db
def test_entity_dictionary_scope_for_members_and_outsiders(client, matrix):
    login(client, matrix, "viewer")
    member_response = client.get(reverse("analysis:entity_dictionary"))
    assert member_response.status_code == 200
    member_content = member_response.content.decode()
    assert "Matrix Project Entity" in member_content
    assert "Matrix Global Entity" in member_content
    assert "Matrix Other Entity" not in member_content

    login(client, matrix, "outsider")
    outsider_response = client.get(reverse("analysis:entity_dictionary"))
    assert outsider_response.status_code == 200
    outsider_content = outsider_response.content.decode()
    assert "Matrix Global Entity" in outsider_content
    assert "Matrix Project Entity" not in outsider_content
    assert "Matrix Other Entity" not in outsider_content


@pytest.mark.django_db
def test_entity_meetings_popup_is_scoped_to_accessible_meetings(client, matrix):
    login(client, matrix, "viewer")

    response = client.get(reverse("analysis:entity_meetings", args=[matrix.entities["project"].id]))
    assert response.status_code == 200
    content = response.content.decode()
    assert "Matrix Meeting A" in content
    assert "Matrix Meeting B" not in content
    assert "Matrix A review mention" not in content
    assert "Matrix B review mention" not in content


@pytest.mark.django_db
def test_project_team_access_tracks_accessible_meetings(client, matrix):
    login(client, matrix, "viewer")
    member_response = client.get(reverse("projects:team", args=[matrix.project.id]))
    assert member_response.status_code == 200
    assert "Matrix Project" in member_response.content.decode()

    analytics = client.get(reverse("projects:analytics", args=[matrix.project.id]))
    assert analytics.status_code == 200
    html = analytics.content.decode()
    assert "Matrix Project Entity" in html
    assert "Matrix Global Entity" in html
    assert "Matrix Other Entity" not in html
    assert "Matrix Meeting B" not in html
    assert "Other Matrix Meeting" not in html

    login(client, matrix, "outsider")
    assert client.get(reverse("projects:team", args=[matrix.project.id])).status_code == 403
    assert client.get(reverse("projects:analytics", args=[matrix.project.id])).status_code == 403


@pytest.mark.django_db
def test_empty_role_membership_has_read_only_all_project_access(client, matrix):
    login(client, matrix, "empty_role")

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    assert_contains_meetings(list_response.content.decode(), a=True, b=True)
    assert client.get(reverse("meetings:export", args=[matrix.meetings["a"].id])).status_code == 200
    assert client.get(reverse("meetings:export", args=[matrix.meetings["b"].id])).status_code == 200
    assert client.post(
        reverse("analysis:mention_action", args=[matrix.mentions["a_review"].id, "approve"]),
    ).status_code == 403
    assert client.post(
        reverse("meetings:speakers", args=[matrix.meetings["a"].id]),
        speaker_assign_payload(matrix, "a_unidentified"),
    ).status_code == 403


@pytest.mark.django_db
def test_bulk_export_exports_only_accessible_selected_meetings(client, matrix):
    login(client, matrix, "viewer")

    response = client.post(
        reverse("meetings:bulk_export"),
        {
            "meeting_ids": [str(matrix.meetings["a"].id), str(matrix.meetings["b"].id)],
            "format": "jsonl",
            "scope": "approved",
        },
    )

    assert response.status_code == 200
    content = response.content.decode()
    assert "Matrix A approved mention" in content
    assert "Matrix B approved mention" not in content


@pytest.mark.django_db
def test_global_review_count_is_scoped_to_accessible_meetings(client, matrix):
    from apps.analysis.context_processors import review_counts

    login(client, matrix, "viewer")
    viewer_request = type("Req", (), {"user": matrix.users["viewer"]})()
    assert review_counts(viewer_request)["global_review_count"] == 1
    list_content = client.get(reverse("meetings:list")).content.decode()
    assert '<span class="nav-badge">1</span>' in list_content

    login(client, matrix, "pm")
    pm_request = type("Req", (), {"user": matrix.users["pm"]})()
    assert review_counts(pm_request)["global_review_count"] == 2

    login(client, matrix, "staff")
    staff_request = type("Req", (), {"user": matrix.users["staff"]})()
    assert review_counts(staff_request)["global_review_count"] == 3

    login(client, matrix, "outsider")
    outsider_request = type("Req", (), {"user": matrix.users["outsider"]})()
    assert review_counts(outsider_request)["global_review_count"] == 0
    outsider_list = client.get(reverse("meetings:list")).content.decode()
    assert 'nav-badge' not in outsider_list


@pytest.mark.django_db
def test_speakers_page_hides_assign_form_for_readonly_actors(client, matrix):
    login(client, matrix, "viewer")
    viewer_a = client.get(reverse("meetings:speakers", args=[matrix.meetings["a"].id]))
    assert viewer_a.status_code == 200
    viewer_content = viewer_a.content.decode()
    assert "Save identity" not in viewer_content
    assert 'name="meeting_speaker_id"' not in viewer_content
    assert "Read only" in viewer_content

    login(client, matrix, "viewer_full")
    vf_b = client.get(reverse("meetings:speakers", args=[matrix.meetings["b"].id]))
    assert vf_b.status_code == 200
    assert "Save identity" not in vf_b.content.decode()

    login(client, matrix, "analyst")
    analyst_b = client.get(reverse("meetings:speakers", args=[matrix.meetings["b"].id]))
    assert analyst_b.status_code == 200
    assert "Save identity" not in analyst_b.content.decode()

    analyst_a = client.get(reverse("meetings:speakers", args=[matrix.meetings["a"].id]))
    assert analyst_a.status_code == 200
    assert "Save identity" in analyst_a.content.decode()
    assert 'name="meeting_speaker_id"' in analyst_a.content.decode()

    login(client, matrix, "pm")
    pm_b = client.get(reverse("meetings:speakers", args=[matrix.meetings["b"].id]))
    assert pm_b.status_code == 200
    assert "Save identity" in pm_b.content.decode()


@pytest.mark.django_db
def test_review_queue_bulk_toolbar_and_checkboxes_follow_can_review(client, matrix):
    login(client, matrix, "viewer_full")
    vf_queue = client.get(reverse("analysis:review_queue")).content.decode()
    assert "Bulk Approve" not in vf_queue
    assert "Bulk Reject" not in vf_queue
    assert 'name="mention_ids"' not in vf_queue
    assert "Read only" in vf_queue

    login(client, matrix, "analyst")
    analyst_queue = client.get(reverse("analysis:review_queue")).content.decode()
    assert "Bulk Approve" in analyst_queue
    assert "Bulk Reject" in analyst_queue
    assert f'name="mention_ids" value="{matrix.mentions["a_review"].id}"' in analyst_queue
    assert f'name="mention_ids" value="{matrix.mentions["b_review"].id}"' not in analyst_queue
    assert "Matrix B review mention" in analyst_queue
    assert "Read only" in analyst_queue


@pytest.mark.django_db
def test_speakers_cta_labels_reflect_can_edit(client, matrix):
    login(client, matrix, "viewer")
    detail = client.get(reverse("meetings:detail", args=[matrix.meetings["a"].id])).content.decode()
    assert "View speakers" in detail
    assert "Identify speakers" not in detail
    list_content = client.get(reverse("meetings:list")).content.decode()
    assert 'title="View speakers"' in list_content
    assert 'title="Identify speakers"' not in list_content

    login(client, matrix, "pm")
    pm_detail = client.get(reverse("meetings:detail", args=[matrix.meetings["a"].id])).content.decode()
    assert "Identify speakers" in pm_detail
    assert "View speakers" not in pm_detail
    pm_list = client.get(reverse("meetings:list")).content.decode()
    assert 'title="Identify speakers"' in pm_list


@pytest.mark.django_db
def test_ner_run_action_permissions_split_run_vs_rerun(matrix):
    from apps.analysis.models import MeetingAnalysisState
    from apps.projects.permissions import can_overwrite_ner_for_meeting, can_run_ner_action

    meeting = matrix.meetings["a"]
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.PENDING},
    )
    meeting.refresh_from_db()

    assert can_run_ner_action(matrix.users["analyst"], meeting) is True
    assert can_overwrite_ner_for_meeting(matrix.users["analyst"], meeting) is False
    assert can_run_ner_action(matrix.users["pm"], meeting) is True
    assert can_overwrite_ner_for_meeting(matrix.users["pm"], meeting) is True

    MeetingAnalysisState.objects.filter(meeting=meeting).update(
        ner_status=MeetingAnalysisState.NerStatus.DONE,
    )
    meeting.refresh_from_db()
    # Invalidate cached reverse OneToOne if present
    if hasattr(meeting, "_state"):
        meeting.analysis_state.refresh_from_db()

    assert can_run_ner_action(matrix.users["analyst"], meeting) is False
    assert can_run_ner_action(matrix.users["pm"], meeting) is True
    assert can_run_ner_action(matrix.users["viewer"], meeting) is False
    assert can_run_ner_action(matrix.users["staff"], meeting) is True