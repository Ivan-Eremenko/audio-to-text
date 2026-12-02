"""HTTP tests for HTMX job-status polling fragments."""

from __future__ import annotations

import pytest
from django.urls import reverse

from apps.analysis.entity_summary_jobs import create_queued_entity_summary_job_for_meeting
from apps.analysis.models import EntitySummaryRunJob, NerRunJob
from apps.analysis.ner_jobs import create_queued_ner_job_for_meeting
from apps.meetings.asr_jobs import create_queued_asr_job_for_meeting
from apps.meetings.models import AsrRunJob
from tests.test_i18n import _switch_language
from tests.test_permission_matrix import build_permission_matrix_fixture
from tests.test_web_asr_ui import _make_audio_stub
from tests.test_web_ner_jobs import _import_transcript, _login


HTMX = {"HTTP_HX_REQUEST": "true"}


@pytest.mark.django_db
def test_asr_status_polls_while_active_then_refreshes(client, tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="poll_asr")
    create_queued_asr_job_for_meeting(meeting, requested_by=fixture.users["pm"])
    _login(client, fixture.users["pm"])
    url = reverse("meetings:meeting_asr_status", args=[meeting.id])

    queued = client.get(url)
    html = queued.content.decode()
    assert queued.status_code == 200
    assert "HX-Refresh" not in queued.headers
    assert 'data-asr-job-status="queued"' in html
    assert 'data-job-poll="1"' in html
    assert 'hx-trigger="every 3s"' in html
    assert "Status updates automatically." in html

    job = AsrRunJob.objects.get(meeting=meeting)
    job.status = AsrRunJob.Status.RUNNING
    job.save(update_fields=["status"])
    running = client.get(url)
    assert 'data-asr-job-status="running"' in running.content.decode()
    assert 'hx-trigger="every 3s"' in running.content.decode()

    job.status = AsrRunJob.Status.SUCCEEDED
    job.save(update_fields=["status"])
    terminal = client.get(url, **HTMX)
    assert terminal["HX-Refresh"] == "true"
    assert 'hx-trigger="every 3s"' not in terminal.content.decode()
    assert 'data-job-poll="1"' not in terminal.content.decode()


@pytest.mark.django_db
def test_ner_status_shows_counters_and_permission_matrix(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="poll_ner",
    )
    job, _ = create_queued_ner_job_for_meeting(
        meeting, requested_by=fixture.users["pm"]
    )
    job.status = NerRunJob.Status.RUNNING
    job.chunks_total = 4
    job.chunks_processed = 2
    job.save(update_fields=["status", "chunks_total", "chunks_processed"])

    url = reverse("analysis:meeting_ner_status", args=[meeting.id])
    _login(client, fixture.users["viewer_full"])
    html = client.get(url).content.decode()
    assert 'data-live-job-status="running"' in html
    assert "2/4" in html
    assert 'data-job-poll="1"' in html

    _login(client, fixture.users["outsider"])
    hidden = client.get(url)
    assert hidden.status_code == 404

    _login(client, fixture.users["pm"])
    job.status = NerRunJob.Status.FAILED
    job.save(update_fields=["status"])
    terminal = client.get(url, **HTMX)
    assert terminal["HX-Refresh"] == "true"
    assert 'hx-trigger="every 3s"' not in terminal.content.decode()


@pytest.mark.django_db
def test_entity_summary_status_and_pipeline_row(client, tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="poll_es")
    job, _ = create_queued_entity_summary_job_for_meeting(
        meeting, requested_by=fixture.users["pm"]
    )
    job.status = EntitySummaryRunJob.Status.RUNNING
    job.chunks_total = 3
    job.chunks_processed = 1
    job.save(update_fields=["status", "chunks_total", "chunks_processed"])
    _login(client, fixture.users["pm"])

    url = reverse("analysis:meeting_entity_summary_status", args=[meeting.id])
    html = client.get(url).content.decode()
    assert 'data-entity-summary-job-status="running"' in html
    assert "1/3" in html
    assert 'data-job-poll="1"' in html

    job.status = EntitySummaryRunJob.Status.SUCCEEDED
    job.save(update_fields=["status"])
    terminal = client.get(url, **HTMX)
    assert terminal["HX-Refresh"] == "true"

    asr_meeting = _make_audio_stub(
        tmp_path, project=fixture.project, sample_id="poll_pipe", title="Pipe Poll"
    )
    create_queued_asr_job_for_meeting(asr_meeting, requested_by=fixture.users["pm"])
    pipe_url = reverse("analysis:pipeline_meeting_status", args=[asr_meeting.id])
    row = client.get(pipe_url).content.decode()
    assert 'data-pipeline-row="1"' in row
    assert 'data-job-poll="1"' in row
    assert 'hx-trigger="every 3s"' in row
    assert 'data-asr-job-status="queued"' in row


@pytest.mark.django_db
def test_meeting_context_status_polls_while_active(client) -> None:
    from apps.analysis.meeting_context_jobs import create_queued_meeting_context_job_for_meeting
    from apps.analysis.models import MeetingSummaryRunJob

    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    job, _ = create_queued_meeting_context_job_for_meeting(
        meeting, requested_by=fixture.users["pm"]
    )
    job.status = MeetingSummaryRunJob.Status.RUNNING
    job.chunks_total = 3
    job.chunks_processed = 1
    job.metadata = {"stage": "reduce"}
    job.save(update_fields=["status", "chunks_total", "chunks_processed", "metadata"])
    _login(client, fixture.users["pm"])
    url = reverse("analysis:meeting_context_job_status", args=[meeting.id])
    html = client.get(url).content.decode()
    assert 'data-meeting-context-job-status="running"' in html
    assert 'data-job-poll="1"' in html
    assert "1/3" in html
    assert "meeting-context-job-head" in html
    assert html.index("meeting-context-job-head") < html.index("meeting-context-steps")
    assert html.index("job-run") < html.index("meeting-context-chunks-help")
    assert "merge chunk summaries into one meeting overview" in html
    assert 'data-meeting-context-step="reduce"' in html
    assert 'data-testid="meeting-context-step-blurb"' in html
    assert 'id="meeting-context-step-tip-reduce"' in html
    assert 'hx-swap-oob="outerHTML"' in html
    assert 'data-testid="meeting-context-status"' in html
    assert ">Running</span>" in html
    job.status = MeetingSummaryRunJob.Status.SUCCEEDED
    job.save(update_fields=["status"])
    terminal = client.get(url, **HTMX)
    assert terminal["HX-Refresh"] == "true"
    assert 'hx-swap-oob=' not in terminal.content.decode()


@pytest.mark.django_db
def test_polling_copy_is_translated(client, tmp_path) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _make_audio_stub(tmp_path, project=fixture.project, sample_id="poll_i18n")
    create_queued_asr_job_for_meeting(meeting, requested_by=fixture.users["pm"])
    _login(client, fixture.users["pm"])
    url = reverse("meetings:meeting_asr_status", args=[meeting.id])

    en_html = client.get(url).content.decode()
    _switch_language(client, "ru", url)
    ru_html = client.get(url).content.decode()
    assert "Status updates automatically." in en_html
    assert "Status updates automatically." not in ru_html
    assert "автомат" in ru_html.lower() or "обновл" in ru_html.lower()
