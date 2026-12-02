"""Focused tests for Web Run NER / Retry / Rerun actions."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.core.management import call_command
from django.urls import reverse

from apps.analysis.models import (
    EntityCategory,
    EntityMention,
    MeetingAnalysisState,
    NerRunHistory,
    NerRunJob,
)
from apps.analysis.services import (
    is_meeting_ml_export_ready,
    is_meeting_ready_for_review,
    mark_ner_running,
)
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting
from tests.test_permission_matrix import build_permission_matrix_fixture

User = get_user_model()
SAMPLE_PATH = Path("tests/fixtures/samples/Demo_meeting.json")


def _login(client, user) -> None:
    client.force_login(user)


def _call_command(name: str, *args: object, **options: object) -> None:
    call_command(name, *args, stdout=StringIO(), stderr=StringIO(), **options)


def _import_transcript(**options: object) -> Meeting:
    options.setdefault("project", "Web NER Project")
    sample_id = str(options.get("sample_id") or "demo_meeting")
    _call_command("import_transcript_json", str(SAMPLE_PATH), **options)
    return Meeting.objects.get(sample_id=sample_id)


def _prediction_row(turn_id: str, **overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "sample_id": "demo_meeting",
        "turn_id": turn_id,
        "mention_text": "CRM",
        "normalized_name": "CRM",
        "canonical_name_hint": "Bitrix24",
        "category": "system",
        "confidence": 0.95,
        "model_id": "web-model",
    }
    row.update(overrides)
    return row


def _prediction_upload(
    turn_id: str,
    *,
    name: str = "predictions.jsonl",
    **overrides: object,
) -> SimpleUploadedFile:
    payload = json.dumps(_prediction_row(turn_id, **overrides), ensure_ascii=False) + "\n"
    return SimpleUploadedFile(name, payload.encode("utf-8"), content_type="application/x-ndjson")


def _run_url(meeting_id) -> str:
    return reverse("analysis:run_meeting_ner", args=[meeting_id])


def _post_run(client, meeting, turn_id: str, *, follow: bool = False, **extra):
    data = {
        "prediction_file": _prediction_upload(turn_id, **extra.pop("pred_overrides", {})),
        "pipeline_version": extra.pop("pipeline_version", "web-v1"),
        "review_threshold": extra.pop("review_threshold", "0.7"),
        "next": extra.pop("next", reverse("analysis:pipeline")),
    }
    if extra.pop("allow_unknown_categories", False):
        data["allow_unknown_categories"] = "true"
    data.update(extra)
    return client.post(_run_url(meeting.id), data, follow=follow)


@pytest.mark.django_db
def test_anonymous_redirects_from_ner_post(client) -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None

    response = _post_run(client, meeting, turn.source_turn_id)
    assert response.status_code == 302
    assert "/login/" in response.url


@pytest.mark.django_db
def test_project_manager_sees_run_form_and_imports_from_pipeline(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(project=fixture.project.name, sample_id="web_pm_ner")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    _login(client, fixture.users["pm"])

    pipeline = client.get(reverse("analysis:pipeline"))
    assert pipeline.status_code == 200
    html = pipeline.content.decode()
    assert "Go to Run live NER" in html
    assert "Import predictions" not in html
    assert _run_url(meeting.id) not in html
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) not in html
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in html
    assert "Model execution from the web is not connected yet" not in html

    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert "Run live NER" in detail
    assert "Import predictions" not in detail
    assert _run_url(meeting.id) not in detail
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) in detail

    response = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        next=reverse("analysis:pipeline"),
    )
    assert response.status_code == 302
    assert response.url == reverse("analysis:pipeline")
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE
    assert EntityMention.objects.filter(meeting=meeting, pipeline_version="web-v1").count() == 1


@pytest.mark.django_db
def test_analyst_with_editable_meeting_can_queue_live_ner_but_not_jsonl(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.PENDING},
    )
    _login(client, fixture.users["analyst"])

    pipeline = client.get(reverse("analysis:pipeline")).content.decode()
    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert "Go to Run live NER" in pipeline
    assert "Run live NER" in detail
    assert "Advanced: import prediction JSONL" not in pipeline
    assert "Advanced: import prediction JSONL" not in detail
    assert "Import predictions" not in pipeline
    assert "Import predictions" not in detail
    assert f'action="{_run_url(meeting.id)}"' not in pipeline
    assert f'action="{_run_url(meeting.id)}"' not in detail
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) not in pipeline
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) in detail
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in pipeline

    response = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="analyst-web",
        pred_overrides={"sample_id": meeting.sample_id},
    )
    assert response.status_code == 403
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    assert not EntityMention.objects.filter(
        meeting=meeting, pipeline_version="analyst-web", is_gold=False
    ).exists()

    live_response = client.post(
        reverse("analysis:start_live_meeting_ner", args=[meeting.id]),
        {
            "next": reverse("analysis:pipeline"),
            "model_id": "fake-model",
        },
    )
    assert live_response.status_code == 302
    assert NerRunJob.objects.filter(
        meeting=meeting, status=NerRunJob.Status.QUEUED
    ).exists()


@pytest.mark.django_db
def test_analyst_cannot_rerun_when_status_is_done(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.DONE},
    )
    _login(client, fixture.users["analyst"])

    pipeline = client.get(reverse("analysis:pipeline")).content.decode()
    assert "Matrix Meeting A" in pipeline
    assert "Rerun NER" not in pipeline
    assert "Rerun live NER" not in pipeline
    assert f'action="{_run_url(meeting.id)}"' not in pipeline
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) not in pipeline

    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert "Rerun NER" not in detail
    assert "Rerun live NER" not in detail
    assert f'action="{_run_url(meeting.id)}"' not in detail

    jsonl_response = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="analyst-rerun-blocked",
        pred_overrides={"sample_id": meeting.sample_id},
    )
    assert jsonl_response.status_code == 403

    live_response = client.post(
        reverse("analysis:start_live_meeting_ner", args=[meeting.id]),
        {
            "next": reverse("analysis:pipeline"),
            "model_id": "fake-model",
        },
    )
    assert live_response.status_code == 403


@pytest.mark.django_db
def test_viewer_roles_cannot_see_actions_or_post(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.PENDING},
    )

    for role in ("viewer", "viewer_full"):
        _login(client, fixture.users[role])
        pipeline = client.get(reverse("analysis:pipeline"))
        html = pipeline.content.decode()
        assert "Matrix Meeting A" in html
        assert f'action="{_run_url(meeting.id)}"' not in html
        assert "Run NER" not in html
        assert "Go to Run live NER" not in html
        assert 'data-pipeline-ner-goto="1"' not in html

        detail = client.get(reverse("meetings:detail", args=[meeting.id]))
        detail_html = detail.content.decode()
        assert f'action="{_run_url(meeting.id)}"' not in detail_html

        response = _post_run(
            client,
            meeting,
            turn.source_turn_id,
            pred_overrides={"sample_id": meeting.sample_id},
        )
        assert response.status_code == 403

    _login(client, fixture.users["outsider"])
    response = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pred_overrides={"sample_id": meeting.sample_id},
    )
    assert response.status_code == 404


@pytest.mark.django_db
def test_web_post_pending_to_done_and_review(client) -> None:
    from apps.projects.models import ProjectMembership

    user = User.objects.create_user(email="web-ner@example.com", password="password")
    meeting = _import_transcript(project="Web NER Transitions")
    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    _login(client, user)

    done_response = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="web-done",
        review_threshold="0.7",
        pred_overrides={"confidence": 0.95},
    )
    assert done_response.status_code == 302
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE

    review_meeting = _import_transcript(
        project="Web NER Transitions",
        sample_id="web_review_meeting",
        meeting_title="Web Review Meeting",
    )
    review_turn = SpeakerTurn.objects.filter(meeting=review_meeting).first()
    assert review_turn is not None

    review_response = _post_run(
        client,
        review_meeting,
        review_turn.source_turn_id,
        pipeline_version="web-review",
        review_threshold="0.7",
        pred_overrides={"confidence": 0.1, "sample_id": "web_review_meeting"},
    )
    assert review_response.status_code == 302
    review_meeting.analysis_state.refresh_from_db()
    assert review_meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW


@pytest.mark.django_db
def test_web_ner_mentions_flow_through_existing_review_and_export(client) -> None:
    from apps.projects.models import ProjectMembership

    user = User.objects.create_user(email="web-review-export@example.com", password="password")
    meeting = _import_transcript(
        project="Web NER Review Export",
        sample_id="web_review_export",
        meeting_title="Web Review Export Meeting",
    )
    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    _login(client, user)

    response = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="web-review-export",
        review_threshold="0.7",
        pred_overrides={
            "sample_id": "web_review_export",
            "confidence": 0.1,
        },
    )
    assert response.status_code == 302
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW
    assert is_meeting_ready_for_review(meeting)

    mention = EntityMention.objects.get(
        meeting=meeting,
        pipeline_version="web-review-export",
        is_gold=False,
    )
    review_response = client.get(
        reverse("analysis:review_queue"),
        {"meeting": str(meeting.id), "scope": "review"},
    )
    assert review_response.status_code == 200
    assert "CRM" in review_response.content.decode()

    approve_response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "approve"]),
        {"next": reverse("analysis:review_queue")},
    )
    assert approve_response.status_code == 302
    mention.refresh_from_db()
    meeting.analysis_state.refresh_from_db()
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert mention.needs_human_review is False
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE
    assert is_meeting_ml_export_ready(meeting)

    pipeline_response = client.get(reverse("analysis:pipeline"))
    assert pipeline_response.status_code == 200
    pipeline_html = pipeline_response.content.decode()
    assert "Export entities" in pipeline_html
    assert f"/meetings/{meeting.id}/export/" in pipeline_html
    assert "scope=non_rejected" in pipeline_html

    export_response = client.get(
        reverse("meetings:export", args=[meeting.id]),
        {"format": "jsonl", "scope": "non_rejected"},
    )
    assert export_response.status_code == 200
    export_body = export_response.content.decode()
    assert '"mention_text": "CRM"' in export_body
    assert '"pipeline_version": "web-review-export"' in export_body


@pytest.mark.django_db
def test_error_retry_works(client) -> None:
    user = User.objects.create_user(email="retry@example.com", password="password")
    meeting = _import_transcript(project="Web NER Retry", sample_id="web_retry")
    from apps.projects.models import ProjectMembership

    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={
            "ner_status": MeetingAnalysisState.NerStatus.ERROR,
            "error_code": "NerRunError",
            "error_message": "Previous failure",
        },
    )
    _login(client, user)

    pipeline = client.get(reverse("analysis:pipeline"))
    pipeline_html = pipeline.content.decode()
    assert "Go to Retry live NER" in pipeline_html
    assert "Import predictions" not in pipeline_html
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in pipeline_html
    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert "Retry live NER" in detail
    assert "Import predictions" not in detail
    assert _run_url(meeting.id) not in detail

    response = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="web-retry",
        pred_overrides={"sample_id": "web_retry"},
    )
    assert response.status_code == 302
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE
    assert meeting.analysis_state.error_message == ""


@pytest.mark.django_db
def test_rerun_supersedes_non_gold_and_preserves_gold(client) -> None:
    user = User.objects.create_user(email="rerun@example.com", password="password")
    meeting = _import_transcript(project="Web NER Rerun", sample_id="web_rerun")
    from apps.projects.models import ProjectMembership

    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    _login(client, user)

    detail_before = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert detail_before.status_code == 200
    detail_before_html = detail_before.content.decode()
    assert "data-ner-runs-trigger" not in detail_before_html
    assert "NER runs:" not in detail_before_html

    gold = EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="gold CRM",
        normalized_text="gold CRM",
        category=EntityCategory.SYSTEM,
        pipeline_version="web-rerun",
        is_gold=True,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
        confidence=1.0,
    )

    first = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="web-rerun",
        pred_overrides={"sample_id": "web_rerun", "confidence": 0.91},
    )
    assert first.status_code == 302
    first_mention = EntityMention.objects.get(
        meeting=meeting,
        pipeline_version="web-rerun",
        is_gold=False,
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )

    detail_after_first = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert detail_after_first.status_code == 200
    detail_after_first_html = detail_after_first.content.decode()
    assert 'data-ner-runs="1"' in detail_after_first_html
    assert "NER runs: 1" in detail_after_first_html
    assert 'data-ner-runs-trigger' in detail_after_first_html

    pipeline = client.get(reverse("analysis:pipeline"))
    pipeline_html = pipeline.content.decode()
    assert "Go to Rerun live NER" in pipeline_html
    assert "Import predictions" not in pipeline_html
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in pipeline_html
    detail_pipeline_source = client.get(
        reverse("meetings:detail", args=[meeting.id])
    ).content.decode()
    assert "Rerun live NER" in detail_pipeline_source
    assert "Import predictions" not in detail_pipeline_source
    assert _run_url(meeting.id) not in detail_pipeline_source

    second = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="web-rerun",
        pred_overrides={"sample_id": "web_rerun", "confidence": 0.92},
    )
    assert second.status_code == 302
    assert not EntityMention.objects.filter(id=first_mention.id).exists()
    gold.refresh_from_db()
    history = NerRunHistory.objects.get(meeting=meeting)
    assert history.mention_count >= 1
    assert history.pipeline_version == "web-rerun"
    assert history.reason == "superseded_by_reimport"
    assert gold.is_gold is True
    assert gold.adjudication_status == EntityMention.AdjudicationStatus.APPROVED

    # Human reject without NerRunHistory must not inflate run history.
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="manual reject",
        normalized_text="manual reject",
        category=EntityCategory.SYSTEM,
        pipeline_version="web-rerun",
        is_gold=False,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.5,
    )

    detail = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert detail.status_code == 200
    detail_html = detail.content.decode()
    assert 'data-ner-runs="2"' in detail_html
    assert 'data-superseded-ner-runs="1"' in detail_html
    assert "NER runs: 2" in detail_html
    assert 'data-ner-runs-trigger' in detail_html
    assert 'id="ner-runs-panel"' in detail_html
    assert reverse("analysis:meeting_ner_runs", args=[meeting.id]) in detail_html

    runs_panel = client.get(reverse("analysis:meeting_ner_runs", args=[meeting.id]))
    assert runs_panel.status_code == 200
    runs_html = runs_panel.content.decode()
    assert 'data-ner-runs-panel' in runs_html
    assert 'data-ner-run-status="active"' in runs_html
    assert 'data-ner-run-status="rejected"' in runs_html
    assert runs_html.count('data-ner-run-status="rejected"') == 1
    assert "active" in runs_html
    assert "rejected" in runs_html

    third = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="web-rerun",
        pred_overrides={"sample_id": "web_rerun", "confidence": 0.93},
    )
    assert third.status_code == 302
    detail_after = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert 'data-ner-runs="3"' in detail_after.content.decode()
    assert 'data-superseded-ner-runs="2"' in detail_after.content.decode()
    assert "NER runs: 3" in detail_after.content.decode()
    assert NerRunHistory.objects.filter(meeting=meeting).count() == 2

    runs_after = client.get(reverse("analysis:meeting_ner_runs", args=[meeting.id]))
    assert runs_after.status_code == 200
    runs_after_html = runs_after.content.decode()
    assert runs_after_html.count('data-ner-run-status="rejected"') == 2
    assert 'data-ner-run-status="active"' in runs_after_html


@pytest.mark.django_db
def test_list_and_detail_entity_counts_exclude_rejected(client) -> None:
    user = User.objects.create_user(email="counts@example.com", password="password")
    meeting = _import_transcript(project="Web NER Counts", sample_id="web_counts")
    from apps.projects.models import ProjectMembership

    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    _login(client, user)

    first = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="web-counts-v1",
        pred_overrides={"sample_id": "web_counts", "confidence": 0.91},
    )
    assert first.status_code == 302

    second = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="web-counts-v1",
        pred_overrides={
            "sample_id": "web_counts",
            "confidence": 0.92,
            "mention_text": "ERP",
            "normalized_name": "ERP",
            "canonical_name_hint": "ERP",
        },
    )
    assert second.status_code == 302

    active_rows = EntityMention.objects.filter(
        meeting=meeting,
        is_gold=False,
    ).exclude(
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    ).count()
    assert active_rows == 1
    assert NerRunHistory.objects.filter(meeting=meeting).count() == 1

    # Human reject must not inflate list/detail entity counts.
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="noise",
        normalized_text="noise",
        category=EntityCategory.SYSTEM,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        confidence=0.1,
    )
    total_rows = EntityMention.objects.filter(meeting=meeting, is_gold=False).count()
    assert total_rows > active_rows

    list_html = client.get(reverse("meetings:list")).content.decode()
    assert f"{active_rows} <span" in list_html
    assert "entities" in list_html
    assert "SYS" in list_html
    # Inflated total (rejected + active) must not appear as the list count.
    assert f"{total_rows} <span" not in list_html

    detail_html = client.get(
        reverse("meetings:detail", args=[meeting.id])
    ).content.decode()
    assert f">{active_rows}</div>" in detail_html or f">{active_rows}</span>" in detail_html
    assert "1" in detail_html
    assert "cats" in detail_html
    mentions_all = detail_html.split('data-filter="all"', 1)[1][:240]
    assert f'data-full-count="{active_rows}"' in mentions_all
    assert f'data-full-count="{total_rows}"' not in mentions_all


@pytest.mark.django_db
def test_already_running_shows_safe_error(client) -> None:
    user = User.objects.create_user(email="running@example.com", password="password")
    meeting = _import_transcript(project="Web NER Running", sample_id="web_running")
    from apps.projects.models import ProjectMembership

    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    mark_ner_running(meeting, pipeline_version="in-flight", model_id="x")
    before = EntityMention.objects.filter(meeting=meeting).count()
    _login(client, user)

    response = _post_run(
        client,
        meeting,
        turn.source_turn_id,
        pipeline_version="duplicate",
        pred_overrides={"sample_id": "web_running"},
        next=reverse("meetings:detail", args=[meeting.id]),
        follow=True,
    )
    assert response.status_code == 200
    assert "already in progress" in response.content.decode().lower()
    assert EntityMention.objects.filter(meeting=meeting).count() == before
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.RUNNING


@pytest.mark.django_db
def test_invalid_jsonl_and_category_failures(client) -> None:
    user = User.objects.create_user(email="badner@example.com", password="password")
    meeting = _import_transcript(project="Web NER Bad", sample_id="web_bad")
    from apps.projects.models import ProjectMembership

    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    _login(client, user)

    detail_next = reverse("meetings:detail", args=[meeting.id])
    bad_json = SimpleUploadedFile(
        "bad.jsonl",
        b"{not json\n",
        content_type="application/x-ndjson",
    )
    invalid = client.post(
        _run_url(meeting.id),
        {
            "prediction_file": bad_json,
            "pipeline_version": "web-bad",
            "review_threshold": "0.7",
            "next": detail_next,
        },
        follow=True,
    )
    assert invalid.status_code == 200
    assert "Failed to parse JSONL" in invalid.content.decode()

    category_fail = client.post(
        _run_url(meeting.id),
        {
            "prediction_file": _prediction_upload(
                turn.source_turn_id,
                sample_id="web_bad",
                category="not_a_real_category",
            ),
            "pipeline_version": "web-bad-cat",
            "review_threshold": "0.7",
            "next": detail_next,
        },
        follow=True,
    )
    assert category_fail.status_code == 200
    assert "NER run failed" in category_fail.content.decode()
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.ERROR

    unmatched = client.post(
        _run_url(meeting.id),
        {
            "prediction_file": _prediction_upload(
                "missing_turn_xyz",
                sample_id="web_bad",
            ),
            "pipeline_version": "web-bad-turn",
            "review_threshold": "0.7",
            "next": detail_next,
        },
        follow=True,
    )
    assert unmatched.status_code == 200
    assert "NER run failed" in unmatched.content.decode()
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert meeting.analysis_state.ner_status != MeetingAnalysisState.NerStatus.RUNNING


@pytest.mark.django_db
def test_detail_and_pipeline_action_labels(client) -> None:
    user = User.objects.create_user(email="labels@example.com", password="password")
    meeting = _import_transcript(project="Web NER Labels", sample_id="web_labels")
    from apps.projects.models import ProjectMembership

    ProjectMembership.objects.create(
        project=meeting.project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    _login(client, user)

    cases = [
        (MeetingAnalysisState.NerStatus.PENDING, "Run live NER"),
        (MeetingAnalysisState.NerStatus.ERROR, "Retry live NER"),
        (MeetingAnalysisState.NerStatus.DONE, "Rerun live NER"),
        (MeetingAnalysisState.NerStatus.REVIEW, "Rerun live NER"),
    ]
    for status, label in cases:
        MeetingAnalysisState.objects.update_or_create(
            meeting=meeting,
            defaults={
                "ner_status": status,
                "error_code": "X" if status == MeetingAnalysisState.NerStatus.ERROR else "",
                "error_message": (
                    "failed" if status == MeetingAnalysisState.NerStatus.ERROR else ""
                ),
            },
        )
        pipeline = client.get(reverse("analysis:pipeline")).content.decode()
        detail = client.get(
            reverse("meetings:detail", args=[meeting.id])
        ).content.decode()
        assert f"Go to {label}" in pipeline
        assert label in detail
        assert "Import predictions" not in pipeline
        assert "Import predictions" not in detail
        assert _run_url(meeting.id) not in pipeline
        assert _run_url(meeting.id) not in detail
        assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in pipeline
        assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) in detail

    MeetingAnalysisState.objects.filter(meeting=meeting).update(
        ner_status=MeetingAnalysisState.NerStatus.RUNNING
    )
    pipeline = client.get(reverse("analysis:pipeline")).content.decode()
    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert 'disabled>Running</button>' in pipeline.replace(" ", "") or ">Running<" in pipeline
    assert 'disabled>Running</button>' in detail.replace(" ", "") or ">Running<" in detail
    assert f'action="{_run_url(meeting.id)}"' not in pipeline
    assert f'action="{_run_url(meeting.id)}"' not in detail
