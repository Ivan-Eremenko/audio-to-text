"""UI tests for EntitySummary queue/process buttons and reports."""

from __future__ import annotations

import json
from unittest.mock import patch
from uuid import uuid4

import pytest
from django.contrib.auth import get_user_model
from django.urls import reverse

from apps.analysis.entity_summary_apply import ApplyEntitySummaryResult
from apps.analysis.entity_summary_export import DEFAULT_ENTITY_SUMMARY_CATEGORIES
from apps.analysis.entity_summary_job_runner import process_queued_entity_summary_jobs
from apps.analysis.entity_summary_pipeline import MeetingEntitySummaryRunResult
from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    EntitySummary,
    EntitySummaryRunJob,
)
from apps.analysis.services import get_or_create_analysis_state
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project, ProjectMembership
from src.contracts.entity_summary import EntitySummaryOutputItem
from tests.test_permission_matrix import build_permission_matrix_fixture

def _setup(client, *, with_entity: bool = True, category: str = EntityCategory.METRIC):
    user = get_user_model().objects.create_user(
        email="esum-ui@example.com",
        password="password",
    )
    client.force_login(user)
    project = Project.objects.create(name="ESum UI Project")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    meeting = Meeting.objects.create(
        project=project,
        title="ESum UI Meeting",
        sample_id="esum_ui_meeting",
    )
    entity = None
    if with_entity:
        entity = EntityDictionary.objects.create(
            project=project,
            canonical_name="Latency",
            category=category,
        )
        EntityMention.objects.create(
            meeting=meeting,
            entity=entity,
            mention_text="Latency",
            normalized_text="Latency",
            category=category,
            pipeline_version="t",
            needs_human_review=False,
        )
    return user, meeting, entity


@pytest.mark.django_db
def test_detail_shows_summarize_button(client, monkeypatch) -> None:
    _user, meeting, _entity = _setup(client)
    monkeypatch.setattr(
        "apps.meetings.views.entity_summary_lm_available",
        lambda: True,
    )
    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    body = response.content.decode()
    assert 'data-testid="entity-summary-btn"' in body
    assert "Summarize" in body
    assert 'data-testid="entity-summary-categories"' in body
    assert 'data-testid="meet-hdr-stats"' in body
    assert 'id="entity-summary-ctrl"' in body
    assert 'name="category"' in body
    assert 'value="metric"' in body
    assert body.index('id="entity-summary-ctrl"') < body.index("Found Entities")
    # Compact metrics live in the header top row; body content starts higher.
    assert body.index('data-testid="meet-hdr-stats"') < body.index("Search transcript")
    assert body.index("Search transcript") < body.index('id="entity-summary-ctrl"')
    cats_start = body.index('data-testid="entity-summary-categories"')
    cats_end = body.index("</div>", cats_start)
    assert "checked" in body[cats_start:cats_end]


@pytest.mark.django_db
def test_detail_hides_button_without_lm(client, monkeypatch) -> None:
    _user, meeting, _entity = _setup(client)
    monkeypatch.setattr(
        "apps.meetings.views.entity_summary_lm_available",
        lambda: False,
    )
    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    assert 'data-testid="entity-summary-btn"' not in response.content.decode()


@pytest.mark.django_db
def test_detail_hides_button_without_edit(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    monkeypatch.setattr(
        "apps.meetings.views.entity_summary_lm_available",
        lambda: True,
    )
    client.force_login(fixture.users["viewer"])
    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    assert 'data-testid="entity-summary-btn"' not in response.content.decode()


@pytest.mark.django_db
def test_queue_creates_job_with_categories(client, monkeypatch) -> None:
    user, meeting, _entity = _setup(client)
    system = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="LangGraph",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        entity=system,
        mention_text="LangGraph",
        normalized_text="LangGraph",
        category=EntityCategory.SYSTEM,
        pipeline_version="t",
        needs_human_review=False,
    )
    monkeypatch.setattr(
        "apps.meetings.views.entity_summary_lm_available",
        lambda: True,
    )
    response = client.post(
        reverse("analysis:start_entity_summary_job", args=[meeting.id]),
        {"category": [EntityCategory.METRIC, EntityCategory.SYSTEM]},
    )
    assert response.status_code == 302
    job = EntitySummaryRunJob.objects.get(meeting=meeting)
    assert job.status == EntitySummaryRunJob.Status.QUEUED
    assert job.requested_by_id == user.id
    assert job.metadata["categories"] == [
        EntityCategory.METRIC,
        EntityCategory.SYSTEM,
    ]

    detail = client.get(reverse("meetings:detail", args=[meeting.id]))
    body = detail.content.decode()
    assert 'data-testid="entity-summary-process-btn"' not in body
    assert "Process summaries" not in body
    assert 'data-testid="entity-summary-job-categories"' in body
    assert 'data-job-poll="1"' in body
    assert "job-run" in body
    assert "is-queued" in body
    assert "Status updates automatically." in body
    assert "MET" in body
    assert "SYS" in body


@pytest.mark.django_db
def test_queue_rejects_empty_categories(client, monkeypatch) -> None:
    _user, meeting, _entity = _setup(client)
    monkeypatch.setattr(
        "apps.meetings.views.entity_summary_lm_available",
        lambda: True,
    )
    response = client.post(
        reverse("analysis:start_entity_summary_job", args=[meeting.id]),
        follow=True,
    )
    assert response.status_code == 200
    assert EntitySummaryRunJob.objects.filter(meeting=meeting).count() == 0
    seed = response.context["inbox_flash_seed"]
    assert any("category" in row["text"].lower() for row in seed)


@pytest.mark.django_db
def test_process_success_flash_and_rows(client, monkeypatch) -> None:
    _user, meeting, entity = _setup(client)
    monkeypatch.setattr(
        "apps.meetings.views.entity_summary_lm_available",
        lambda: True,
    )
    client.post(
        reverse("analysis:start_entity_summary_job", args=[meeting.id]),
        {"category": [EntityCategory.METRIC]},
    )
    client.get(reverse("meetings:detail", args=[meeting.id]))

    item = EntitySummaryOutputItem(
        group_id=uuid4(),
        entity_id=entity.id,
        canonical_name=entity.canonical_name,
        category=EntityCategory.METRIC,
        meeting_speaker_id=None,
        speaker_label="Unknown speaker",
        summary_text="Summary text about Latency.",
        relation_type="current_state",
        source_mention_ids=[],
    )
    report = {
        "kind": "entity_summary",
        "ran_at": "2026-01-01T00:00:00+00:00",
        "triple_count": 1,
        "created": 1,
        "model_id": "fake",
        "items": [
            {
                "entity_name": entity.canonical_name,
                "speaker_label": "Unknown speaker",
                "relation_type": "current_state",
                "summary_text": "Summary text about Latency.",
            }
        ],
    }
    fake = MeetingEntitySummaryRunResult(
        ok=True,
        dry_run=False,
        triple_count=1,
        chunk_count=1,
        model_id="fake",
        response_items=[item],
        ui_report=report,
        apply=ApplyEntitySummaryResult(created=1, dry_run=False),
    )
    captured: dict = {}

    def _run(meeting_arg, **kwargs):
        captured.update(kwargs)
        state = get_or_create_analysis_state(meeting_arg)
        metadata = {**(state.metadata or {})}
        metadata["entity_summary"] = {
            "status": "ok",
            "ui_report": report,
            "triple_count": 1,
            "model_id": "fake",
        }
        state.metadata = metadata
        state.save(update_fields=["metadata", "updated_at"])
        EntitySummary.objects.create(
            meeting=meeting_arg,
            entity=entity,
            summary_text="Summary text about Latency.",
            relation_type="current_state",
        )
        return fake

    with patch(
        "apps.analysis.entity_summary_job_runner.run_meeting_entity_summaries",
        side_effect=_run,
    ):
        result = process_queued_entity_summary_jobs(limit=1, meeting=meeting)

    assert result.claimed == 1
    assert result.succeeded == 1
    assert captured.get("categories") == (EntityCategory.METRIC,)
    assert EntitySummary.objects.filter(meeting=meeting).count() == 1
    job = EntitySummaryRunJob.objects.get(meeting=meeting)
    assert job.status == EntitySummaryRunJob.Status.SUCCEEDED

    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    body = response.content.decode()
    assert 'data-testid="entity-summary-report-btn"' in body
    assert "entity-summary-report" in body
    ctrl_idx = body.index('id="entity-summary-ctrl"')
    report_idx = body.index('data-testid="entity-summary-report-btn"')
    found_idx = body.index("Found Entities")
    assert ctrl_idx < report_idx < found_idx


@pytest.mark.django_db
def test_process_permission_denied(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    EntitySummaryRunJob.objects.create(
        meeting=meeting,
        status=EntitySummaryRunJob.Status.QUEUED,
        requested_by=fixture.users["pm"],
        metadata={"categories": list(DEFAULT_ENTITY_SUMMARY_CATEGORIES)},
    )
    client.force_login(fixture.users["viewer"])
    from django.urls import NoReverseMatch

    with pytest.raises(NoReverseMatch):
        reverse("analysis:process_entity_summary_job", args=[meeting.id])
    start = client.post(
        reverse("analysis:start_entity_summary_job", args=[meeting.id]),
        {"category": [EntityCategory.METRIC]},
    )
    assert start.status_code == 403


@pytest.mark.django_db
def test_trigger_analytics_summaries_queues_job(client) -> None:
    user, meeting, _entity = _setup(client)
    response = client.post(
        reverse("meetings:trigger_analytics", args=[meeting.id]),
        {"action": "summaries"},
    )
    assert response.status_code == 302
    job = EntitySummaryRunJob.objects.get(meeting=meeting)
    assert job.status == EntitySummaryRunJob.Status.QUEUED
    assert job.requested_by_id == user.id
    assert job.metadata["categories"] == list(DEFAULT_ENTITY_SUMMARY_CATEGORIES)
    assert EntitySummary.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_delete_entity_summaries_by_category(client, monkeypatch) -> None:
    _user, meeting, entity = _setup(client)
    monkeypatch.setattr(
        "apps.meetings.views.entity_summary_lm_available",
        lambda: True,
    )
    keep_entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="Checkout",
        category=EntityCategory.BUSINESS_PROCESS,
    )
    EntityMention.objects.create(
        meeting=meeting,
        entity=keep_entity,
        mention_text="Checkout",
        normalized_text="Checkout",
        category=EntityCategory.BUSINESS_PROCESS,
        pipeline_version="t",
        needs_human_review=False,
    )
    keep = EntitySummary.objects.create(
        meeting=meeting,
        entity=keep_entity,
        summary_text="Keep process summary",
        relation_type="current_state",
    )
    remove = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="Remove metric summary",
        relation_type="problem",
    )
    state = get_or_create_analysis_state(meeting)
    state.metadata = {
        **(state.metadata or {}),
        "entity_summary": {
            "status": "ok",
            "triple_count": 2,
            "model_id": "fake",
            "ui_report": {
                "kind": "entity_summary",
                "created": 2,
                "triple_count": 2,
                "model_id": "fake",
                "items": [],
            },
        },
        "entity_summaries_count": 2,
    }
    state.save(update_fields=["metadata", "updated_at"])

    detail = client.get(reverse("meetings:detail", args=[meeting.id]))
    body = detail.content.decode()
    assert 'data-testid="entity-summary-delete-categories-btn"' in body
    assert "Delete selected categories" in body

    response = client.post(
        reverse("analysis:delete_entity_summaries_by_category", args=[meeting.id]),
        data={"category": [EntityCategory.METRIC]},
    )
    assert response.status_code == 302
    assert EntitySummary.objects.filter(meeting=meeting, id=keep.id).exists()
    assert not EntitySummary.objects.filter(id=remove.id).exists()
    state.refresh_from_db()
    assert state.metadata["entity_summaries_count"] == 1


@pytest.mark.django_db
def test_delete_entity_summaries_by_category_requires_selection(client) -> None:
    _user, meeting, entity = _setup(client)
    row = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="Keep",
        relation_type="current_state",
    )
    response = client.post(
        reverse("analysis:delete_entity_summaries_by_category", args=[meeting.id]),
        data={},
    )
    assert response.status_code == 302
    assert EntitySummary.objects.filter(id=row.id).exists()


@pytest.mark.django_db
def test_delete_entity_summaries_by_category_permission_denied(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="Latency",
        category=EntityCategory.METRIC,
    )
    row = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="x",
        relation_type="current_state",
    )
    client.force_login(fixture.users["viewer"])
    response = client.post(
        reverse("analysis:delete_entity_summaries_by_category", args=[meeting.id]),
        data={"category": [EntityCategory.METRIC]},
    )
    assert response.status_code == 403
    assert EntitySummary.objects.filter(id=row.id).exists()


@pytest.mark.django_db
def test_delete_entity_summaries_removes_selected(client) -> None:
    _user, meeting, entity = _setup(client)
    keep = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="Keep me",
        relation_type="current_state",
    )
    entity2 = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="Throughput",
        category=EntityCategory.METRIC,
    )
    remove = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity2,
        summary_text="Remove me",
        relation_type="proposal",
    )
    state = get_or_create_analysis_state(meeting)
    state.metadata = {
        **(state.metadata or {}),
        "entity_summary": {
            "status": "ok",
            "triple_count": 2,
            "model_id": "fake",
            "ui_report": {
                "kind": "entity_summary",
                "created": 2,
                "triple_count": 2,
                "model_id": "fake",
                "items": [],
            },
        },
        "entity_summaries_count": 2,
    }
    state.save(update_fields=["metadata", "updated_at"])

    response = client.post(
        reverse("analysis:delete_entity_summaries", args=[meeting.id]),
        data=json.dumps({"summary_ids": [str(remove.id)]}),
        content_type="application/json",
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["ok"] is True
    assert payload["deleted"] == 1
    assert EntitySummary.objects.filter(meeting=meeting, id=keep.id).exists()
    assert not EntitySummary.objects.filter(id=remove.id).exists()
    assert len(payload["report"]["items"]) == 1
    assert payload["report"]["items"][0]["summary_id"] == str(keep.id)
    assert payload["report"]["delete_url"]
    state.refresh_from_db()
    assert state.metadata["entity_summaries_count"] == 1


@pytest.mark.django_db
def test_delete_entity_summaries_permission_denied(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="Latency",
        category=EntityCategory.METRIC,
    )
    row = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="x",
        relation_type="current_state",
    )
    client.force_login(fixture.users["viewer"])
    response = client.post(
        reverse("analysis:delete_entity_summaries", args=[meeting.id]),
        data=json.dumps({"summary_ids": [str(row.id)]}),
        content_type="application/json",
    )
    assert response.status_code == 403
    assert EntitySummary.objects.filter(id=row.id).exists()


@pytest.mark.django_db
def test_detail_report_includes_summary_id_and_delete_url(client) -> None:
    _user, meeting, entity = _setup(client)
    row = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="Latency is high.",
        relation_type="problem",
    )
    state = get_or_create_analysis_state(meeting)
    state.metadata = {
        **(state.metadata or {}),
        "entity_summary": {
            "status": "ok",
            "triple_count": 1,
            "model_id": "fake",
            "ui_report": {
                "kind": "entity_summary",
                "created": 1,
                "triple_count": 1,
                "model_id": "fake",
                "items": [
                    {
                        "entity_name": entity.canonical_name,
                        "speaker_label": "Unknown speaker",
                        "category": EntityCategory.METRIC,
                        "relation_type": "problem",
                        "summary_text": "Latency is high.",
                    }
                ],
            },
        },
    }
    state.save(update_fields=["metadata", "updated_at"])

    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    report = response.context["entity_summary_report"]
    assert report["items"][0]["summary_id"] == str(row.id)
    assert report["delete_url"] == reverse(
        "analysis:delete_entity_summaries",
        args=[meeting.id],
    )
    body = response.content.decode()
    assert 'data-testid="entity-summary-report-delete"' in body
    assert 'data-testid="entity-summary-export-btn"' in body
    assert "Download JSON" in body
    assert reverse("analysis:export_entity_summaries", args=[meeting.id]) in body
    assert str(row.id) in body


@pytest.mark.django_db
def test_export_entity_summaries_downloads_json(client) -> None:
    _user, meeting, entity = _setup(client)
    row = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="Latency is high across the cluster.",
        relation_type="problem",
    )
    response = client.get(
        reverse("analysis:export_entity_summaries", args=[meeting.id]),
    )
    assert response.status_code == 200
    assert response["Content-Type"].startswith("application/json")
    assert "attachment;" in response["Content-Disposition"]
    assert "entity-summaries.json" in response["Content-Disposition"]
    payload = json.loads(response.content.decode())
    assert payload["kind"] == "entity_summary"
    assert payload["meeting_id"] == str(meeting.id)
    assert payload["triple_count"] == 1
    assert payload["items"][0]["summary_id"] == str(row.id)
    assert payload["items"][0]["summary_text"] == "Latency is high across the cluster."
    assert payload["items"][0]["entity_name"] == "Latency"

@pytest.mark.django_db
def test_detail_shows_entity_panel_summaries(client) -> None:
    _user, meeting, entity = _setup(client)
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="Speaker_1")
    EntitySummary.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        entity=entity,
        summary_text="Latency spiked after the deploy and remains elevated.",
        relation_type="problem",
    )
    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    body = response.content.decode()
    assert 'data-testid="entity-panel-summaries"' in body
    assert 'data-testid="entity-panel-summary"' in body
    assert 'data-open-entity-summary-for' in body
    assert f'data-entity-id="{entity.id}"' in body
    assert 'data-entity-name="Latency"' in body
    assert 'role="button"' in body
    assert "Speaker_1" in body
    assert "problem" in body
    assert "Latency spiked after the deploy" in body
    assert 'class="entity-item"' in body
    assert "data-entity-key=" in body
    assert "hx-get=" in body and "entities/quotes" in body
    assert "entity-summary-report" in body


@pytest.mark.django_db
def test_detail_hides_entity_panel_summaries_when_absent(client) -> None:
    _user, meeting, _entity = _setup(client)
    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    body = response.content.decode()
    assert 'data-testid="entity-panel-summary"' not in body
    assert 'data-testid="entity-panel-summaries"' not in body
    assert 'class="entity-item"' in body


@pytest.mark.django_db
def test_detail_entity_summary_report_includes_duration(client) -> None:
    from apps.analysis.models import EntitySummaryRunJob

    _user, meeting, entity = _setup(client)
    EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="Latency is high.",
        relation_type="problem",
    )
    job = EntitySummaryRunJob.objects.create(
        meeting=meeting,
        status=EntitySummaryRunJob.Status.SUCCEEDED,
        metadata={"duration_sec": 45.2},
    )
    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    report = response.context["entity_summary_report"]
    assert report is not None
    assert report.get("duration_sec") == 45.2
    assert report.get("duration_label") == "45.2s"

