"""Focused tests for Day 5 honest ML entry points."""

from __future__ import annotations

from io import StringIO

import pytest
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.urls import reverse

from apps.analysis.models import MeetingAnalysisState
from apps.meetings.models import Meeting
from apps.projects.models import Project, ProjectMembership
from tests.fixture_paths import SAMPLE_PATH
from tests.test_permission_matrix import build_permission_matrix_fixture

User = get_user_model()


def _login(client, user):
    client.force_login(user)


def _seed_status_board(user: User) -> dict[str, Meeting]:
    project = Project.objects.create(name="Pipeline Board Project")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    meetings = {}
    for status in MeetingAnalysisState.NerStatus:
        # Import a real transcript so NER CTAs are not suppressed (no-transcript guard).
        call_command(
            "import_transcript_json",
            str(SAMPLE_PATH),
            project=project.name,
            meeting_title=f"Status {status.label}",
            sample_id=f"pipe_{status.value}",
            stdout=StringIO(),
            stderr=StringIO(),
        )
        meeting = Meeting.objects.get(sample_id=f"pipe_{status.value}")
        kwargs = {
            "ner_status": status.value,
            "pipeline_version": f"pipe-{status.value}",
            "model_id": f"model-{status.value}",
        }
        if status == MeetingAnalysisState.NerStatus.ERROR:
            kwargs["error_code"] = "NER_FAILED"
            kwargs["error_message"] = "Synthetic pipeline failure"
        MeetingAnalysisState.objects.update_or_create(meeting=meeting, defaults=kwargs)
        meetings[status.value] = meeting
    return meetings


@pytest.mark.django_db
def test_anonymous_redirects_for_new_entrypoints(client) -> None:
    for name in ("core:upload_meeting", "analysis:pipeline"):
        response = client.get(reverse(name))
        assert response.status_code == 302
        assert "/login/" in response.url


@pytest.mark.django_db
def test_meetings_list_shows_status_chip_counts(client) -> None:
    user = User.objects.create_user(email="chips@example.com", password="password")
    _login(client, user)
    meetings = _seed_status_board(user)
    from apps.analysis.models import EntityCategory, EntityMention

    EntityMention.objects.create(
        meeting=meetings["done"],
        mention_text="needs review",
        normalized_text="needs review",
        category=EntityCategory.SYSTEM,
        needs_human_review=True,
    )

    response = client.get(reverse("meetings:list"))
    assert response.status_code == 200
    content = response.content.decode()
    assert "chip-with-count" in content
    assert "chip-count" in content
    assert ">5</span>" in content or "chip-count\">5<" in content
    assert "Needs Review" in content
    assert "NER Done" in content
    assert "Pending" in content
    assert "Dashboard" not in content
    assert reverse("core:upload_meeting") in content


@pytest.mark.django_db
def test_sidebar_and_list_wire_real_entrypoints(client) -> None:
    user = User.objects.create_user(email="nav@example.com", password="password")
    _login(client, user)
    ProjectMembership.objects.create(
        project=Project.objects.create(name="Nav Project"),
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    list_html = list_response.content.decode()
    assert 'href="/dashboard/"' not in list_html
    assert "Dashboard" not in list_html
    assert reverse("meetings:list") in list_html
    assert reverse("analysis:pipeline") in list_html
    assert "Not implemented yet" not in list_html
    assert "aria-disabled=\"true\"" not in list_html
    assert reverse("core:upload_meeting") in list_html
    assert "Upload Meeting" in list_html
    assert "nav-item active" in list_html
    assert "chip-with-count" in list_html


@pytest.mark.django_db
def test_upload_page_is_honest_audio_and_telemost_entrypoint(client) -> None:
    user = User.objects.create_user(email="upload@example.com", password="password")
    project = Project.objects.create(name="Upload Entry Project")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    _login(client, user)

    response = client.get(reverse("core:upload_meeting"))
    assert response.status_code == 200
    content = response.content.decode()
    assert "Web upload is not connected yet" not in content
    assert "Telemost transcript" in content
    assert "Upload audio" in content
    assert 'name="audio"' in content
    assert 'name="upload_audio"' in content
    assert "pending" in content
    assert 'enctype="multipart/form-data"' in content
    assert 'type="file"' in content
    assert "Import Telemost transcript" in content
    assert 'accept=".txt,text/plain"' in content
    assert 'accept="application/json,.json"' not in content
    assert "prediction JSONL next" not in content

    # Incomplete POST must not create a meeting.
    before = Meeting.objects.count()
    post_response = client.post(
        reverse("core:upload_meeting"),
        {"project": str(project.id), "title": "Should not create"},
    )
    assert post_response.status_code == 200
    assert Meeting.objects.count() == before


@pytest.mark.django_db
def test_pipeline_board_shows_all_statuses_and_errors(client) -> None:
    user = User.objects.create_user(email="pipe@example.com", password="password")
    _login(client, user)
    meetings = _seed_status_board(user)

    response = client.get(reverse("analysis:pipeline"))
    assert response.status_code == 200
    content = response.content.decode()
    for status in MeetingAnalysisState.NerStatus:
        assert status.label in content
        assert meetings[status.value].title in content
    assert "NER_FAILED" in content
    assert "Synthetic pipeline failure" in content
    assert "Model execution from the web is not connected yet" not in content
    assert "Go to Run live NER" in content
    assert "Go to Retry live NER" in content
    assert "Go to Rerun live NER" in content
    assert "Advanced: import prediction JSONL" not in content
    assert 'data-pipeline-ner-goto="1"' in content
    assert "#ner-ctrl" in content
    assert "return confirm(" not in content
    assert "Next step" in content
    assert "Live jobs can be queued" not in content
    assert "Last NER error" in content
    assert "Review Queue" in content
    assert "Upload setup" not in content

@pytest.mark.django_db
def test_pipeline_readiness_gates_review_and_export_ctas(client) -> None:
    from apps.analysis.models import EntityCategory, EntityMention

    user = User.objects.create_user(email="ready@example.com", password="password")
    _login(client, user)
    project = Project.objects.create(name="Readiness CTA Project")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        project=project.name,
        meeting_title="Pending CTA Meeting",
        sample_id="cta_pending",
        stdout=StringIO(),
        stderr=StringIO(),
    )
    pending = Meeting.objects.get(sample_id="cta_pending")
    MeetingAnalysisState.objects.update_or_create(
        meeting=pending,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.PENDING},
    )
    call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        project=project.name,
        meeting_title="Review CTA Meeting",
        sample_id="cta_review",
        stdout=StringIO(),
        stderr=StringIO(),
    )
    review = Meeting.objects.get(sample_id="cta_review")
    MeetingAnalysisState.objects.update_or_create(
        meeting=review,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.REVIEW},
    )
    EntityMention.objects.create(
        meeting=review,
        mention_text="needs review",
        normalized_text="needs review",
        category=EntityCategory.SYSTEM,
        needs_human_review=True,
    )

    response = client.get(reverse("analysis:pipeline"))
    assert response.status_code == 200
    content = response.content.decode()
    assert "Review mentions" in content
    assert "Export ready" in content
    assert f"/analysis/review/?meeting={review.id}" in content
    # Export stays a next-step CTA when review is not primary; no duplicate row-acts.
    assert f"/meetings/{review.id}/export/" not in content
    assert f"/analysis/review/?meeting={pending.id}" not in content
    assert f"/meetings/{pending.id}/export/" not in content
    assert 'data-next-step="run"' in content
    assert 'data-next-step="review"' in content
    assert reverse("meetings:detail", args=[review.id]) in content
    assert reverse("meetings:detail", args=[pending.id]) in content


@pytest.mark.django_db
def test_pipeline_and_meetings_respect_role_scoping(client) -> None:
    fixture = build_permission_matrix_fixture()
    MeetingAnalysisState.objects.create(
        meeting=fixture.meetings["a"],
        ner_status=MeetingAnalysisState.NerStatus.DONE,
        pipeline_version="matrix-v1",
    )
    MeetingAnalysisState.objects.create(
        meeting=fixture.meetings["b"],
        ner_status=MeetingAnalysisState.NerStatus.ERROR,
        error_code="OTHER_ERR",
        error_message="Should stay hidden from outsider",
    )
    MeetingAnalysisState.objects.create(
        meeting=fixture.meetings["other"],
        ner_status=MeetingAnalysisState.NerStatus.RUNNING,
        pipeline_version="other-v1",
    )

    _login(client, fixture.users["outsider"])
    outsider_list = client.get(reverse("meetings:list"))
    assert outsider_list.status_code == 200
    outsider_html = outsider_list.content.decode()
    assert "Matrix Meeting A" not in outsider_html
    assert "Other Matrix Meeting" not in outsider_html
    assert "chip-count\">0<" in outsider_html or 'chip-count">0</span>' in outsider_html

    outsider_pipe = client.get(reverse("analysis:pipeline"))
    assert outsider_pipe.status_code == 200
    assert "Matrix Meeting A" not in outsider_pipe.content.decode()
    assert "Other Matrix Meeting" not in outsider_pipe.content.decode()

    _login(client, fixture.users["viewer"])
    viewer_pipe = client.get(reverse("analysis:pipeline"))
    assert viewer_pipe.status_code == 200
    viewer_html = viewer_pipe.content.decode()
    assert "Matrix Meeting A" in viewer_html
    assert "Matrix Meeting B" not in viewer_html
    assert "Other Matrix Meeting" not in viewer_html

    viewer_list = client.get(reverse("meetings:list"))
    assert viewer_list.status_code == 200
    viewer_list_html = viewer_list.content.decode()
    assert "Matrix Meeting A" in viewer_list_html
    assert "Other Matrix Meeting" not in viewer_list_html
    assert "Dashboard" not in viewer_list_html
