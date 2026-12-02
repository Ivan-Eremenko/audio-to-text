"""Focused tests for Pipeline control-panel next-step UX."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.urls import reverse

from apps.analysis.models import (
    EntityCategory,
    EntityMention,
    MeetingAnalysisState,
)
from apps.analysis.services import mark_ner_failed, mark_ner_running
from apps.meetings.models import Meeting
from apps.projects.models import ProjectMembership
from tests.test_permission_matrix import build_permission_matrix_fixture

User = get_user_model()
SAMPLE_PATH = Path("tests/fixtures/samples/Demo_meeting.json")


def _login(client, user) -> None:
    client.force_login(user)


def _import_transcript(**options: object) -> Meeting:
    options.setdefault("project", "Pipeline Control Project")
    sample_id = str(options.get("sample_id") or "demo_meeting")
    call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        stdout=StringIO(),
        stderr=StringIO(),
        **options,
    )
    return Meeting.objects.get(sample_id=sample_id)


def _make_pm(meeting: Meeting, email: str = "pipe-ctrl@example.com"):
    user = User.objects.create_user(email=email, password="password")
    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    return user


@pytest.mark.django_db
def test_pending_editor_sees_run_ner_next_step(client) -> None:
    meeting = _import_transcript(sample_id="ctrl_pending_editor")
    user = _make_pm(meeting, "pending-editor@example.com")
    _login(client, user)

    response = client.get(reverse("analysis:pipeline"))
    assert response.status_code == 200
    html = response.content.decode()
    assert 'data-next-step="run"' in html
    assert "Go to Run live NER" in html
    assert "Advanced: import prediction JSONL" not in html
    assert "Import predictions" not in html
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) not in html
    assert reverse("analysis:run_meeting_ner", args=[meeting.id]) not in html
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in html
    assert 'data-pipeline-ner-goto="1"' in html
    assert "Open the meeting NER panel" in html
    assert "import prediction JSONL as a fallback" not in html.lower()


@pytest.mark.django_db
def test_pending_viewer_sees_waiting_for_ner(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.PENDING},
    )
    _login(client, fixture.users["viewer"])

    response = client.get(reverse("analysis:pipeline"))
    html = response.content.decode()
    assert "Matrix Meeting A" in html
    assert 'data-next-step="blocked"' in html
    assert "Waiting for NER" in html
    assert reverse("analysis:run_meeting_ner", args=[meeting.id]) not in html
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) not in html
    assert "Advanced: import prediction JSONL" not in html
    assert "Run live NER" not in html
    assert "Run NER" not in html


@pytest.mark.django_db
def test_running_shows_in_progress_without_form(client) -> None:
    meeting = _import_transcript(sample_id="ctrl_running")
    user = _make_pm(meeting, "running-ctrl@example.com")
    mark_ner_running(meeting, pipeline_version="in-flight", model_id="x")
    _login(client, user)

    response = client.get(reverse("analysis:pipeline"))
    html = response.content.decode()
    assert 'data-next-step="running"' in html
    assert "NER is running" in html
    assert f'action="{reverse("analysis:run_meeting_ner", args=[meeting.id])}"' not in html
    assert "disabled>Running</button>" in html.replace(" ", "") or ">Running<" in html


@pytest.mark.django_db
def test_error_editor_sees_retry_and_sanitized_message(client) -> None:
    meeting = _import_transcript(sample_id="ctrl_error")
    user = _make_pm(meeting, "error-ctrl@example.com")
    mark_ner_failed(
        meeting,
        "PathLeakError",
        message="Failed reading /home/user/secret/preds.jsonl for import",
    )
    meeting.analysis_state.refresh_from_db()
    # Keep a raw diagnostic away from the UI field.
    meeting.analysis_state.metadata = {
        **(meeting.analysis_state.metadata or {}),
        "raw_error_message": "/home/user/secret/preds.jsonl TRACEBACK",
    }
    meeting.analysis_state.save(update_fields=["metadata", "updated_at"])
    _login(client, user)

    response = client.get(reverse("analysis:pipeline"))
    html = response.content.decode()
    assert 'data-next-step="retry"' in html
    assert "Go to Retry live NER" in html
    assert "Last NER error" in html
    assert "PathLeakError" in html
    assert "[path]" in html
    assert "/home/user/secret/preds.jsonl" not in html
    assert "TRACEBACK" not in html
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) not in html
    assert reverse("analysis:run_meeting_ner", args=[meeting.id]) not in html
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in html

    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert "Last NER error" in detail
    assert "/home/user/secret/preds.jsonl" not in detail
    assert "TRACEBACK" not in detail
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) in detail
    assert "Advanced: import prediction JSONL" not in detail
    assert reverse("analysis:run_meeting_ner", args=[meeting.id]) not in detail


@pytest.mark.django_db
def test_error_viewer_sees_failed_without_retry_form(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={
            "ner_status": MeetingAnalysisState.NerStatus.ERROR,
            "error_code": "NerRunError",
            "error_message": "Sanitized failure",
        },
    )
    _login(client, fixture.users["viewer"])

    response = client.get(reverse("analysis:pipeline"))
    html = response.content.decode()
    assert 'data-next-step="blocked"' in html
    assert "NER failed" in html
    assert "Sanitized failure" in html
    assert reverse("analysis:run_meeting_ner", args=[meeting.id]) not in html
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) not in html
    assert "Retry NER" not in html
    assert "Retry live NER" not in html


@pytest.mark.django_db
def test_review_ready_shows_review_mentions_cta(client) -> None:
    meeting = _import_transcript(sample_id="ctrl_review")
    user = _make_pm(meeting, "review-ctrl@example.com")
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.REVIEW},
    )
    EntityMention.objects.create(
        meeting=meeting,
        mention_text="needs review",
        normalized_text="needs review",
        category=EntityCategory.SYSTEM,
        needs_human_review=True,
    )
    _login(client, user)

    response = client.get(reverse("analysis:pipeline"))
    html = response.content.decode()
    assert 'data-next-step="review"' in html
    assert "Review mentions" in html
    assert f"/analysis/review/?meeting={meeting.id}" in html
    # Rerun stays on the meeting NER panel; Pipeline only deep-links there.
    assert "Go to Rerun live NER" in html
    assert 'data-live-ner-rerun-warning="1"' not in html
    assert "Advanced: import prediction JSONL" not in html
    assert "Import predictions" not in html
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) not in html
    assert reverse("analysis:run_meeting_ner", args=[meeting.id]) not in html
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in html

    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert 'data-live-ner-action="1"' in detail
    assert 'data-live-ner-rerun-warning="1"' in detail
    assert "Advanced: import prediction JSONL" not in detail
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) in detail
    assert reverse("analysis:run_meeting_ner", args=[meeting.id]) not in detail


@pytest.mark.django_db
def test_export_ready_shows_export_cta(client) -> None:
    meeting = _import_transcript(sample_id="ctrl_export")
    user = _make_pm(meeting, "export-ctrl@example.com")
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.DONE},
    )
    EntityMention.objects.create(
        meeting=meeting,
        mention_text="crm",
        normalized_text="crm",
        category=EntityCategory.SYSTEM,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )
    _login(client, user)

    response = client.get(reverse("analysis:pipeline"))
    html = response.content.decode()
    assert 'data-next-step="export"' in html
    assert "Export entities" in html
    assert "scope=non_rejected" in html
    assert reverse("meetings:export", args=[meeting.id]) in html
    assert reverse("meetings:detail", args=[meeting.id]) in html
    assert "Go to Rerun live NER" in html
    assert 'data-live-ner-rerun-warning="1"' not in html
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in html

@pytest.mark.django_db
def test_pipeline_counts_avoid_cartesian_join(client) -> None:
    """Pipeline aggregates must not JOIN mentions×turns in one COUNT query."""
    from django.db import connection
    from django.test.utils import CaptureQueriesContext

    from apps.diarization.models import SpeakerTurn
    from apps.meetings.models import MeetingSpeaker
    from apps.projects.models import Project

    user = User.objects.create_user(email="pipe-counts@example.com", password="password")
    project = Project.objects.create(name="Pipeline Counts Project")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    meeting = Meeting.objects.create(
        project=project,
        title="Pipeline Dense Meeting",
        sample_id="pipe_dense_m",
    )
    MeetingAnalysisState.objects.create(
        meeting=meeting,
        ner_status=MeetingAnalysisState.NerStatus.DONE,
    )
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="S1")
    for i in range(40):
        SpeakerTurn.objects.create(
            meeting=meeting,
            meeting_speaker=speaker,
            source_turn_id=f"pipe_turn_{i:04d}",
            start_s=float(i),
            end_s=float(i) + 1.0,
            text=f"turn {i}",
        )
    for i in range(20):
        EntityMention.objects.create(
            meeting=meeting,
            meeting_speaker=speaker,
            mention_text=f"ent {i}",
            normalized_text=f"ent {i}",
            category=EntityCategory.SYSTEM,
            needs_human_review=(i < 3),
            adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
        )

    _login(client, user)
    with CaptureQueriesContext(connection) as ctx:
        response = client.get(reverse("analysis:pipeline"))

    assert response.status_code == 200
    body = response.content.decode()
    assert "Pipeline Dense Meeting" in body
    assert 'class="flag">3</span>' in body

    heavy = [
        q["sql"]
        for q in ctx.captured_queries
        if "COUNT(" in q["sql"].upper()
        and "speaker_turns" in q["sql"]
        and "entity_mentions" in q["sql"]
    ]
    assert heavy == []
