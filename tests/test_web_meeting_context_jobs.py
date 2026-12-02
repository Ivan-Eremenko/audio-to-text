"""Web tests for meeting-context generate/retry control and HTMX status."""

from __future__ import annotations

import json
import re
from unittest.mock import patch

import pytest
from django.test import Client
from django.urls import reverse

from apps.analysis.meeting_context_jobs import create_queued_meeting_context_job_for_meeting
from apps.analysis.meeting_context_models import (
    MeetingContextModelCatalog,
    default_meeting_context_model_id,
    load_meeting_context_model_catalog,
)
from apps.analysis.models import MeetingSummary, MeetingSummaryRunJob
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting
from tests.test_i18n import _switch_language
from tests.test_permission_matrix import build_permission_matrix_fixture
from tests.test_web_job_status_polling import HTMX
from tests.test_web_ner_jobs import _login

READY_MODEL = "ready-context-model"


def _ready_catalog() -> MeetingContextModelCatalog:
    return MeetingContextModelCatalog(
        models=(READY_MODEL,),
        default_model_id=READY_MODEL,
    )


def _patch_ready_catalog(monkeypatch) -> None:
    catalog = _ready_catalog()

    def _load(**_kwargs):
        return catalog

    monkeypatch.setattr(
        "apps.analysis.meeting_context_models.load_meeting_context_model_catalog",
        _load,
    )
    monkeypatch.setattr(
        "apps.analysis.meeting_context_ui.load_meeting_context_model_catalog",
        _load,
    )
    monkeypatch.setattr(
        "apps.analysis.views.load_meeting_context_model_catalog",
        _load,
    )


def _start_url(meeting) -> str:
    return reverse("analysis:start_meeting_context_job", args=[meeting.id])


def _status_url(meeting) -> str:
    return reverse("analysis:meeting_context_job_status", args=[meeting.id])


def _detail_url(meeting) -> str:
    return reverse("meetings:detail", args=[meeting.id])


def test_catalog_prefers_meeting_context_then_entity_summary_then_ready(
    monkeypatch,
) -> None:
    monkeypatch.setenv("MEETING_CONTEXT_MODEL", "ctx-model")
    monkeypatch.setenv("ENTITY_SUMMARY_MODEL", "es-model")
    assert default_meeting_context_model_id() == "ctx-model"

    class Provider:
        def list_models(self, **_kwargs):
            return ["other", "ctx-model"]

    catalog = load_meeting_context_model_catalog(provider=Provider())
    assert catalog.default_model_id == "ctx-model"
    assert catalog.models == ("other", "ctx-model")

    monkeypatch.delenv("MEETING_CONTEXT_MODEL")

    class EsProvider:
        def list_models(self, **_kwargs):
            return ["es-model", "other"]

    es_catalog = load_meeting_context_model_catalog(provider=EsProvider())
    assert default_meeting_context_model_id() == "es-model"
    assert es_catalog.default_model_id == "es-model"

    monkeypatch.delenv("ENTITY_SUMMARY_MODEL")

    class ReadyProvider:
        def list_models(self, **_kwargs):
            return ["first-ready", "second"]

    ready = load_meeting_context_model_catalog(provider=ReadyProvider())
    assert ready.default_model_id == "first-ready"


def _panel_url(meeting) -> str:
    return reverse("analysis:meeting_context_panel", args=[meeting.id])


def _delete_url(meeting) -> str:
    return reverse("analysis:delete_meeting_context", args=[meeting.id])


def _export_url(meeting) -> str:
    return reverse("analysis:export_meeting_context", args=[meeting.id])


def _apply_sample_context(meeting, *, model_id: str = "llm-model"):
    from apps.analysis.meeting_context_apply import apply_meeting_context
    from apps.analysis.meeting_context_export import export_meeting_context
    from src.contracts.meeting_context import MeetingContextDocument

    export = export_meeting_context(meeting)
    turn_ids = [str(turn.id) for turn in SpeakerTurn.objects.filter(meeting=meeting)]
    apply_meeting_context(
        meeting,
        MeetingContextDocument.model_validate(
            {
                "summary_text": (
                    "Meeting covers procurement planning. "
                    "Excel is mentioned only as an export file."
                ),
                "purpose": "Form a procurement plan.",
                "workstreams": [
                    {
                        "name": "Procurement",
                        "description": "Items and dates.",
                        "source_turn_ids": turn_ids[:1] or ["t0"],
                    }
                ],
                "decisions_or_outcomes": ["Keep Excel incidental."],
                "central_domain_terms": ["procurement"],
                "incidental_terms": ["Excel"],
                "source_turn_ids": turn_ids,
                "source_refs": [],
            }
        ),
        transcript_input_hash=export.transcript_input_hash,
        model_id=model_id,
    )
    return turn_ids


@pytest.mark.django_db
def test_detail_shows_generate_control_for_editor(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _login(client, fixture.users["pm"])
    html = client.get(_detail_url(meeting)).content.decode()
    assert 'id="meeting-context-ctrl"' in html
    assert 'data-testid="meet-hdr-ctrls"' in html
    assert html.index('data-testid="meet-hdr-ctrls"') < html.index('id="ner-ctrl"')
    assert html.index('id="ner-ctrl"') < html.index('id="meeting-context-ctrl"')
    assert 'data-testid="meeting-context-btn"' in html
    assert "Generate context" in html
    assert READY_MODEL in html
    assert "Whole-meeting overview for topic compatibility" in html
    assert 'data-testid="meeting-context-status"' in html
    assert "Missing" in html
    assert 'data-testid="meeting-context-view"' not in html
    assert "data-meeting-context-trigger" not in html
    assert 'data-testid="meeting-context-export"' not in html


@pytest.mark.django_db
def test_detail_hides_start_button_for_viewer(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _login(client, fixture.users["viewer"])
    html = client.get(_detail_url(meeting)).content.decode()
    assert 'id="meeting-context-ctrl"' in html
    assert 'data-testid="meeting-context-btn"' not in html
    assert reverse("analysis:start_meeting_context_job", args=[meeting.id]) not in html


@pytest.mark.django_db
def test_empty_transcript_blocks_start(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = Meeting.objects.create(
        project=fixture.project,
        title="No turns",
        sample_id="ctx_empty",
    )
    _patch_ready_catalog(monkeypatch)
    _login(client, fixture.users["pm"])
    html = client.get(_detail_url(meeting)).content.decode()
    assert "This meeting has no transcript to summarize." in html
    assert "disabled" in html
    response = client.post(_start_url(meeting), {"model_id": READY_MODEL}, follow=True)
    assert response.status_code == 200
    assert MeetingSummaryRunJob.objects.filter(meeting=meeting).count() == 0
    assert "This meeting has no transcript to summarize." in response.content.decode()


@pytest.mark.django_db
def test_queue_reuses_active_job_and_pins_model(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _login(client, fixture.users["pm"])
    first = client.post(_start_url(meeting), {"model_id": READY_MODEL}, follow=True)
    assert first.status_code == 200
    job = MeetingSummaryRunJob.objects.get(meeting=meeting)
    assert job.status == MeetingSummaryRunJob.Status.QUEUED
    assert job.requested_by_id == fixture.users["pm"].id
    assert job.metadata.get("requested_model_id") == READY_MODEL

    detail = first.content.decode()
    assert 'data-job-poll="1"' in detail
    assert "is-queued" in detail
    assert "Meeting context job queued" not in detail
    assert "data-meeting-context-ctrl-msg" not in detail
    assert 'data-testid="meeting-context-ctrl-msg"' not in detail
    assert "Status updates automatically." in detail
    assert 'data-testid="meeting-context-steps"' in detail
    assert 'data-testid="meeting-context-step-blurb"' in detail
    assert detail.count('data-testid="meeting-context-step-blurb"') == 1
    assert 'role="tooltip"' in detail
    assert "read speaker turns and split the transcript into chunks" in detail
    assert "Waiting for a worker" in detail
    assert 'data-testid="meeting-context-btn"' not in detail
    assert 'id="meeting-context-status-chip"' in detail
    assert 'data-testid="meeting-context-status">Queued</span>' in detail
    assert 'data-meeting-context-status="queued"' in detail

    second = client.post(_start_url(meeting), {"model_id": READY_MODEL})
    assert second.status_code == 302
    assert MeetingSummaryRunJob.objects.filter(meeting=meeting).count() == 1


@pytest.mark.django_db
def test_retry_after_failed_job(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    job, _ = create_queued_meeting_context_job_for_meeting(meeting)
    job.mark_failed("boom")
    _login(client, fixture.users["pm"])
    first = client.get(_detail_url(meeting)).content.decode()
    assert "Retry" in first
    assert 'data-testid="meeting-context-ctrl-msg"' in first
    assert "Last meeting context error — boom" in first
    assert 'data-testid="meeting-context-job-error"' not in first
    second = client.get(_detail_url(meeting)).content.decode()
    assert "Retry" in second
    assert "Last meeting context error" not in second
    assert "boom" not in second
    assert 'data-testid="meeting-context-job-error"' not in second
    response = client.post(_start_url(meeting), {"model_id": READY_MODEL})
    assert response.status_code == 302
    assert (
        MeetingSummaryRunJob.objects.filter(
            meeting=meeting, status=MeetingSummaryRunJob.Status.QUEUED
        ).count()
        == 1
    )


@pytest.mark.django_db
def test_kill_switch_blocks_enqueue(client, monkeypatch, settings) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    settings.MEETING_CONTEXT_DISABLED_PROJECT_IDS = [str(meeting.project_id)]
    _patch_ready_catalog(monkeypatch)
    _login(client, fixture.users["pm"])
    html = client.get(_detail_url(meeting)).content.decode()
    assert "Meeting context is disabled for this project." in html
    response = client.post(_start_url(meeting), {"model_id": READY_MODEL}, follow=True)
    assert MeetingSummaryRunJob.objects.filter(meeting=meeting).count() == 0
    assert "Meeting context is disabled for this project." in response.content.decode()


@pytest.mark.django_db
def test_invalid_model_and_post_only(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _login(client, fixture.users["pm"])
    get_response = client.get(_start_url(meeting))
    assert get_response.status_code == 405
    missing = client.post(_start_url(meeting), {}, follow=True)
    assert MeetingSummaryRunJob.objects.filter(meeting=meeting).count() == 0
    assert "Select a loaded model" in missing.content.decode()
    assert "data-meeting-context-ctrl-msg" in missing.content.decode()
    assert "data-dismiss-ctrl-msg" in missing.content.decode()
    bad = client.post(_start_url(meeting), {"model_id": "not-ready"}, follow=True)
    assert MeetingSummaryRunJob.objects.filter(meeting=meeting).count() == 0
    assert "Select a loaded model" in bad.content.decode()


@pytest.mark.django_db
def test_csrf_required_for_start(monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    csrf_client = Client(enforce_csrf_checks=True)
    csrf_client.force_login(fixture.users["pm"])
    denied = csrf_client.post(_start_url(meeting), {"model_id": READY_MODEL})
    assert denied.status_code == 403
    csrf_client.get(_detail_url(meeting))
    token = csrf_client.cookies["csrftoken"].value
    with patch(
        "apps.analysis.views.load_meeting_context_model_catalog",
        return_value=_ready_catalog(),
    ):
        allowed = csrf_client.post(
            _start_url(meeting),
            {"model_id": READY_MODEL, "csrfmiddlewaretoken": token},
        )
    assert allowed.status_code == 302
    assert MeetingSummaryRunJob.objects.filter(meeting=meeting).count() == 1


@pytest.mark.django_db
def test_status_polls_progress_then_refreshes(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    job, _ = create_queued_meeting_context_job_for_meeting(
        meeting, requested_by=fixture.users["pm"]
    )
    job.status = MeetingSummaryRunJob.Status.RUNNING
    job.chunks_total = 4
    job.chunks_processed = 2
    job.metadata = {**(job.metadata or {}), "stage": "map"}
    job.save(
        update_fields=["status", "chunks_total", "chunks_processed", "metadata"]
    )
    _login(client, fixture.users["pm"])
    detail = client.get(_detail_url(meeting)).content.decode()
    assert 'data-testid="meeting-context-status">Running</span>' in detail
    assert 'data-testid="meeting-context-status">Queued</span>' not in detail
    assert 'data-meeting-context-status="running"' in detail

    html = client.get(_status_url(meeting)).content.decode()
    assert 'data-meeting-context-job-status="running"' in html
    assert 'data-meeting-context-job-stage="map"' in html
    assert "2/4" in html
    assert "Map" in html
    assert "the model writes a short summary of each chunk" in html
    assert "is chunks processed / total" in html
    assert 'data-meeting-context-step="map"' in html
    assert "is-current" in html
    assert 'data-testid="meeting-context-step-blurb"' in html
    assert 'id="meeting-context-step-tip-map"' in html
    assert 'role="tooltip"' in html
    assert 'data-job-poll="1"' in html
    assert "Generating…" in html
    assert 'id="meeting-context-status-chip"' in html
    assert 'hx-swap-oob="outerHTML"' in html
    assert 'data-testid="meeting-context-status"' in html
    assert ">Running</span>" in html

    job.status = MeetingSummaryRunJob.Status.SUCCEEDED
    job.save(update_fields=["status"])
    terminal = client.get(_status_url(meeting), **HTMX)
    assert terminal["HX-Refresh"] == "true"
    assert 'hx-trigger="every 3s"' not in terminal.content.decode()


@pytest.mark.django_db
def test_status_and_start_permission_matrix(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    create_queued_meeting_context_job_for_meeting(meeting)

    _login(client, fixture.users["viewer_full"])
    assert client.get(_status_url(meeting)).status_code == 200
    denied = client.post(_start_url(meeting), {"model_id": READY_MODEL})
    assert denied.status_code == 403

    _login(client, fixture.users["outsider"])
    assert client.get(_status_url(meeting)).status_code == 404
    assert client.post(_start_url(meeting), {"model_id": READY_MODEL}).status_code == 404

    _login(client, fixture.users["analyst"])
    allowed = client.post(_start_url(meeting), {"model_id": READY_MODEL})
    assert allowed.status_code == 302


@pytest.mark.django_db
def test_catalog_unavailable_disables_start(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]

    def _load(**_kwargs):
        return MeetingContextModelCatalog(
            models=(),
            default_model_id="",
            error="connection refused",
        )

    monkeypatch.setattr(
        "apps.analysis.meeting_context_ui.load_meeting_context_model_catalog",
        _load,
    )
    _login(client, fixture.users["pm"])
    html = client.get(_detail_url(meeting)).content.decode()
    assert "Loaded model list unavailable. Start is disabled." in html
    assert "disabled" in html


@pytest.mark.django_db
def test_ready_and_stale_status_labels(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _apply_sample_context(meeting)
    _login(client, fixture.users["pm"])
    html = client.get(_detail_url(meeting)).content.decode()
    assert "No embedding" in html
    assert "Refresh context" in html
    assert "View summary" in html
    assert 'data-testid="meeting-context-view"' in html
    assert 'data-testid="meeting-context-export"' in html
    assert "Download JSON" in html
    assert reverse("analysis:meeting_context_panel", args=[meeting.id]) in html
    assert reverse("analysis:export_meeting_context", args=[meeting.id]) in html
    row = MeetingSummary.objects.get(meeting=meeting)
    row.is_stale = True
    row.save(update_fields=["is_stale"])
    stale_html = client.get(_detail_url(meeting)).content.decode()
    assert "Stale" in stale_html
    assert "View summary" in stale_html


@pytest.mark.django_db
def test_meeting_context_panel_shows_stored_summary(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    turn_ids = _apply_sample_context(meeting)
    _login(client, fixture.users["viewer"])
    html = client.get(_detail_url(meeting)).content.decode()
    assert 'data-testid="meeting-context-btn"' not in html
    assert 'data-testid="meeting-context-view"' in html
    assert 'data-testid="meeting-context-export"' in html
    assert reverse("analysis:export_meeting_context", args=[meeting.id]) in html

    panel = client.get(_panel_url(meeting))
    assert panel.status_code == 200
    body = panel.content.decode()
    assert 'data-meeting-context-panel' in body
    assert "Form a procurement plan." in body
    assert "Procurement" in body
    assert "Items and dates." in body
    assert "Keep Excel incidental." in body
    assert "procurement" in body
    assert "Excel" in body
    assert "source_turn_ids" not in body
    for turn_id in turn_ids:
        assert turn_id not in body
    assert 'data-testid="meeting-context-delete"' not in body
    assert reverse("analysis:delete_meeting_context", args=[meeting.id]) not in body


@pytest.mark.django_db
def test_export_meeting_context_downloads_json(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    turn_ids = _apply_sample_context(meeting)
    row = MeetingSummary.objects.get(meeting=meeting)
    _login(client, fixture.users["viewer"])

    assert client.post(_export_url(meeting)).status_code == 405
    response = client.get(_export_url(meeting))
    assert response.status_code == 200
    assert response["Content-Type"].startswith("application/json")
    assert "attachment;" in response["Content-Disposition"]
    assert "meeting-context.json" in response["Content-Disposition"]
    payload = json.loads(response.content.decode())
    assert payload["kind"] == "meeting_context"
    assert payload["meeting_id"] == str(meeting.id)
    assert payload["summary_id"] == str(row.id)
    assert payload["purpose"] == "Form a procurement plan."
    assert payload["summary_text"].startswith("Meeting covers procurement planning.")
    assert payload["workstreams"] == [
        {"name": "Procurement", "description": "Items and dates."}
    ]
    assert payload["decisions_or_outcomes"] == ["Keep Excel incidental."]
    assert payload["central_domain_terms"] == ["procurement"]
    assert payload["incidental_terms"] == ["Excel"]
    assert payload["model_name"] == "llm-model"
    assert "source_turn_ids" not in json.dumps(payload)
    for turn_id in turn_ids:
        assert turn_id not in json.dumps(payload)

    _login(client, fixture.users["pm"])
    missing = Meeting.objects.create(
        project=fixture.project,
        title="No context yet",
        sample_id="no_ctx_export",
    )
    assert client.get(_export_url(missing)).status_code == 404


@pytest.mark.django_db
def test_meeting_context_panel_permissions(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _apply_sample_context(meeting)

    _login(client, fixture.users["outsider"])
    assert client.get(_panel_url(meeting)).status_code == 404
    assert client.get(_export_url(meeting)).status_code == 404

    _login(client, fixture.users["viewer"])
    assert client.get(_panel_url(meeting)).status_code == 200
    assert client.get(_export_url(meeting)).status_code == 200
    assert client.post(_delete_url(meeting)).status_code == 403
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 1


@pytest.mark.django_db
def test_editor_can_delete_meeting_context_from_panel(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _apply_sample_context(meeting)
    _login(client, fixture.users["pm"])
    panel = client.get(_panel_url(meeting))
    assert panel.status_code == 200
    body = panel.content.decode()
    assert 'data-testid="meeting-context-delete"' in body
    assert reverse("analysis:delete_meeting_context", args=[meeting.id]) in body

    assert client.get(_delete_url(meeting)).status_code == 405
    deleted = client.post(_delete_url(meeting))
    assert deleted.status_code == 302
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 0
    html = client.get(_detail_url(meeting), follow=True).content.decode()
    assert 'data-testid="meeting-context-view"' not in html
    assert 'data-testid="meeting-context-export"' not in html
    assert "Missing" in html
    assert "Meeting context deleted." in html


@pytest.mark.django_db
def test_csrf_required_for_delete(monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _apply_sample_context(meeting)
    csrf_client = Client(enforce_csrf_checks=True)
    csrf_client.force_login(fixture.users["pm"])
    denied = csrf_client.post(_delete_url(meeting))
    assert denied.status_code == 403
    csrf_client.get(_detail_url(meeting))
    token = csrf_client.cookies["csrftoken"].value
    allowed = csrf_client.post(
        _delete_url(meeting),
        {"csrfmiddlewaretoken": token},
    )
    assert allowed.status_code == 302
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_stub_summary_does_not_show_view_button(client, monkeypatch) -> None:
    from src.contracts.meeting_context import MEETING_CONTEXT_STUB_MODEL_NAME

    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    MeetingSummary.objects.create(
        meeting=meeting,
        summary_text="Stub overview. Not an LLM row.",
        model_name=MEETING_CONTEXT_STUB_MODEL_NAME,
    )
    _login(client, fixture.users["pm"])
    html = client.get(_detail_url(meeting)).content.decode()
    assert 'data-testid="meeting-context-view"' not in html
    assert 'data-testid="meeting-context-export"' not in html
    panel = client.get(_panel_url(meeting))
    assert panel.status_code == 200
    assert "No meeting context for this meeting." in panel.content.decode()
    assert "Stub overview" not in panel.content.decode()
    assert 'data-testid="meeting-context-delete"' not in panel.content.decode()
    assert client.get(_export_url(meeting)).status_code == 404


@pytest.mark.django_db
def test_meeting_context_control_follows_locale(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    _patch_ready_catalog(monkeypatch)
    _login(client, fixture.users["pm"])
    url = _detail_url(meeting)
    en = client.get(url).content.decode()
    assert "Meeting context" in en
    assert "Generate context" in en
    _switch_language(client, "ru", url)
    ru = client.get(url).content.decode()
    assert "Meeting context" not in ru
    assert "Контекст встречи" in ru
    assert "Сформировать контекст" in ru
    _apply_sample_context(meeting)
    ru_ready = client.get(url).content.decode()
    assert "Показать сводку" in ru_ready
    assert "Скачать JSON" in ru_ready
    panel = client.get(_panel_url(meeting))
    assert panel.status_code == 200
    panel_html = panel.content.decode()
    assert "Сводка" in panel_html
    assert "Цель" in panel_html
    assert "Направления работы" in panel_html
    assert "Удалить контекст встречи" in panel_html


def _list_context_chip(html: str, title: str) -> tuple[str, str]:
    marker = f'<div class="mt-title">{title}</div>'
    idx = html.find(marker)
    assert idx != -1, f"meeting title not found: {title}"
    chunk = html[idx : idx + 4000]
    match = re.search(
        r'data-testid="meeting-context-list-status"[^>]*'
        r'data-meeting-context-status="([^"]+)"[^>]*>\s*'
        r'<span class="d"></span>\s*([^<]+)',
        chunk,
    )
    assert match, chunk[:800]
    return match.group(1), match.group(2).strip()


def test_overlay_meeting_context_job_status_prefers_active_job() -> None:
    from types import SimpleNamespace

    from apps.analysis.meeting_context_ui import overlay_meeting_context_job_status

    queued = SimpleNamespace(status=MeetingSummaryRunJob.Status.QUEUED)
    running = SimpleNamespace(status=MeetingSummaryRunJob.Status.RUNNING)
    failed = SimpleNamespace(status=MeetingSummaryRunJob.Status.FAILED)
    assert (
        overlay_meeting_context_job_status(
            classification="missing",
            active_job=queued,
            latest_job=queued,
        )
        == "queued"
    )
    assert (
        overlay_meeting_context_job_status(
            classification="eligible",
            active_job=running,
            latest_job=running,
        )
        == "running"
    )
    assert (
        overlay_meeting_context_job_status(
            classification="missing",
            active_job=None,
            latest_job=failed,
        )
        == "error"
    )
    assert (
        overlay_meeting_context_job_status(
            classification="eligible",
            active_job=None,
            latest_job=failed,
        )
        == "ready"
    )
    assert (
        overlay_meeting_context_job_status(
            classification="stale",
            active_job=None,
            latest_job=None,
        )
        == "stale"
    )


@pytest.mark.django_db
def test_meetings_list_shows_meeting_context_status_chips(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    missing = fixture.meetings["a"]
    with_context = fixture.meetings["b"]
    _apply_sample_context(with_context)
    row = MeetingSummary.objects.get(meeting=with_context)
    row.is_stale = True
    row.save(update_fields=["is_stale"])

    running_meeting = Meeting.objects.create(
        project=fixture.project,
        organizer_membership=fixture.memberships["pm"],
        title="Context Running Meeting",
        sample_id="ctx_list_running",
    )
    MeetingSummaryRunJob.objects.create(
        meeting=running_meeting,
        status=MeetingSummaryRunJob.Status.RUNNING,
    )
    failed_meeting = Meeting.objects.create(
        project=fixture.project,
        organizer_membership=fixture.memberships["pm"],
        title="Context Failed Meeting",
        sample_id="ctx_list_failed",
    )
    MeetingSummaryRunJob.objects.create(
        meeting=failed_meeting,
        status=MeetingSummaryRunJob.Status.FAILED,
        error_message="boom",
    )

    def _no_export(*_args, **_kwargs):
        raise AssertionError("meetings list must not re-hash transcript for context chips")

    def _no_catalog(**_kwargs):
        raise AssertionError("meetings list must not load the LLM catalog")

    monkeypatch.setattr(
        "apps.analysis.meeting_context_ui.export_meeting_context",
        _no_export,
    )
    monkeypatch.setattr(
        "apps.analysis.meeting_context_ui.load_meeting_context_model_catalog",
        _no_catalog,
    )

    _login(client, fixture.users["pm"])
    html = client.get(reverse("meetings:list")).content.decode()
    assert "Context Status" in html
    assert _list_context_chip(html, missing.title) == ("missing", "Missing")
    assert _list_context_chip(html, with_context.title) == ("stale", "Stale")
    assert _list_context_chip(html, running_meeting.title) == ("running", "Running")
    assert _list_context_chip(html, failed_meeting.title) == ("error", "Error")

    row.is_stale = False
    row.save(update_fields=["is_stale"])
    html_fresh = client.get(reverse("meetings:list")).content.decode()
    assert _list_context_chip(html_fresh, with_context.title) == (
        "unembedded",
        "No embedding",
    )


@pytest.mark.django_db
def test_meetings_list_context_status_follows_locale(client) -> None:
    fixture = build_permission_matrix_fixture()
    _login(client, fixture.users["pm"])
    url = reverse("meetings:list")
    en = client.get(url).content.decode()
    assert "Context Status" in en
    assert "Missing" in en
    _switch_language(client, "ru", url)
    ru = client.get(url).content.decode()
    assert "Статус контекста" in ru
    assert "Отсутствует" in ru
    assert "Context Status" not in ru
