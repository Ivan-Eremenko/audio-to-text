"""Focused tests for web live NER job creation."""

from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.urls import NoReverseMatch, reverse

from apps.analysis.models import EntityCategory, EntityMention, MeetingAnalysisState, NerRunJob
from apps.analysis.ner_executor import (
    LiveNerExecutorMetadata,
    LiveNerExecutorResult,
)
from apps.analysis.ner_jobs import create_queued_ner_job_for_meeting
from apps.analysis.services import (
    finish_ner_run,
    is_meeting_ml_export_ready,
    is_meeting_ready_for_review,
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
    options.setdefault("project", "Web Live NER Project")
    sample_id = str(options.get("sample_id") or "demo_meeting")
    _call_command("import_transcript_json", str(SAMPLE_PATH), **options)
    return Meeting.objects.get(sample_id=sample_id)


def _live_url(meeting_id) -> str:
    return reverse("analysis:start_live_meeting_ner", args=[meeting_id])


def _status_url(meeting_id) -> str:
    return reverse("analysis:meeting_ner_status", args=[meeting_id])


def _jsonl_url(meeting_id) -> str:
    return reverse("analysis:run_meeting_ner", args=[meeting_id])


def _post_live(
    client,
    meeting,
    *,
    next_url=None,
    model_id: str | None = "fake-model",
    follow: bool = False,
):
    data = {
        "next": next_url or reverse("analysis:pipeline"),
    }
    if model_id is not None:
        data["model_id"] = model_id
    return client.post(_live_url(meeting.id), data, follow=follow)


@dataclass(frozen=True)
class _FakeNerRunResult:
    mentions_created: int = 2
    turns_matched: int = 1
    rows_read: int = 2
    rows_with_turn_id: int = 2
    pipeline_version: str = "web-live-ner-v1"
    model_id: str = "fake-model"
    warnings: tuple[str, ...] = ()


def _fake_success_result(meeting: Meeting) -> LiveNerExecutorResult:
    return LiveNerExecutorResult(
        run=_FakeNerRunResult(),
        metadata=LiveNerExecutorMetadata(
            chunks_total=1,
            chunks_processed=1,
            experiment_id="E2",
            prompt_version="writer-v1",
            model_id="fake-model",
            context_window=1,
            limit_turns=None,
            failed_chunks=0,
            latency_sec=0.05,
            prompt_tokens=4,
            completion_tokens=2,
            total_tokens=6,
        ),
    )


@pytest.mark.django_db
def test_create_queued_ner_job_helper_reuses_active_job() -> None:
    meeting = _import_transcript(sample_id="helper_reuse")
    user = User.objects.create_user(email="helper@example.com", password="password")

    first, created = create_queued_ner_job_for_meeting(meeting, requested_by=user)
    assert created is True
    assert first.status == NerRunJob.Status.QUEUED
    assert first.requested_by_id == user.id
    assert first.experiment_id == "E5"
    assert first.pipeline_version == "web-live-ner-v1"
    assert first.context_mode == "history"

    second, created_again = create_queued_ner_job_for_meeting(
        meeting, requested_by=user
    )
    assert created_again is False
    assert second.id == first.id
    assert NerRunJob.objects.filter(meeting=meeting).count() == 1


@pytest.mark.django_db
def test_anonymous_redirects_from_live_ner_post(client) -> None:
    meeting = _import_transcript(sample_id="anon_live")
    response = _post_live(client, meeting)
    assert response.status_code == 302
    assert "/login/" in response.url
    assert NerRunJob.objects.count() == 0


@pytest.mark.django_db
def test_project_manager_can_queue_live_ner_job(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="pm_live_queue",
    )
    _login(client, fixture.users["pm"])

    response = _post_live(
        client,
        meeting,
        next_url=reverse("analysis:pipeline"),
    )
    assert response.status_code == 302
    assert response.url == reverse("analysis:pipeline")

    job = NerRunJob.objects.get(meeting=meeting)
    assert job.status == NerRunJob.Status.QUEUED
    assert job.requested_by_id == fixture.users["pm"].id
    state = MeetingAnalysisState.objects.filter(meeting=meeting).first()
    if state is not None:
        assert state.ner_status != MeetingAnalysisState.NerStatus.RUNNING


@pytest.mark.django_db
def test_live_ner_requires_explicit_model_selection(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="missing_live_model",
    )
    _login(client, fixture.users["pm"])

    response = _post_live(
        client,
        meeting,
        model_id=None,
        next_url=reverse("meetings:detail", args=[meeting.id]),
        follow=True,
    )

    assert response.status_code == 200
    assert "Select a loaded model before starting live NER." in response.content.decode()
    assert not NerRunJob.objects.filter(meeting=meeting).exists()


@pytest.mark.django_db
def test_analyst_with_editable_meeting_can_queue_live_ner(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.PENDING},
    )
    _login(client, fixture.users["analyst"])

    response = _post_live(client, meeting)
    assert response.status_code == 302
    job = NerRunJob.objects.get(meeting=meeting)
    assert job.status == NerRunJob.Status.QUEUED
    assert job.requested_by_id == fixture.users["analyst"].id


@pytest.mark.django_db
def test_analyst_cannot_queue_live_ner_rerun_when_done(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.DONE},
    )
    _login(client, fixture.users["analyst"])

    pipeline = client.get(reverse("analysis:pipeline")).content.decode()
    assert "Rerun live NER" not in pipeline
    assert _live_url(meeting.id) not in pipeline

    response = _post_live(client, meeting)
    assert response.status_code == 403
    assert NerRunJob.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_viewer_roles_cannot_see_or_post_live_ner(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = fixture.meetings["a"]
    MeetingAnalysisState.objects.update_or_create(
        meeting=meeting,
        defaults={"ner_status": MeetingAnalysisState.NerStatus.PENDING},
    )

    for role in ("viewer", "viewer_full"):
        _login(client, fixture.users[role])
        pipeline = client.get(reverse("analysis:pipeline"))
        html = pipeline.content.decode()
        assert "Matrix Meeting A" in html
        assert _live_url(meeting.id) not in html
        assert "Run live NER" not in html

        detail = client.get(reverse("meetings:detail", args=[meeting.id]))
        detail_html = detail.content.decode()
        assert _live_url(meeting.id) not in detail_html
        assert "Process NER job" not in detail_html

        response = _post_live(client, meeting)
        assert response.status_code == 403

    with pytest.raises(NoReverseMatch):
        reverse("analysis:process_meeting_ner_job", args=[meeting.id])

    _login(client, fixture.users["outsider"])
    response = _post_live(client, meeting)
    assert response.status_code == 404
    assert NerRunJob.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_duplicate_active_job_returns_safe_message(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="dup_live_job",
    )
    _login(client, fixture.users["pm"])
    detail_url = reverse("meetings:detail", args=[meeting.id])

    first = _post_live(client, meeting, next_url=detail_url, follow=True)
    assert first.status_code == 200
    assert NerRunJob.objects.filter(meeting=meeting).count() == 1
    assert b"Live NER job queued" in first.content

    second = _post_live(client, meeting, next_url=detail_url, follow=True)
    assert second.status_code == 200
    assert NerRunJob.objects.filter(meeting=meeting).count() == 1
    assert b"already queued" in second.content


@pytest.mark.django_db
def test_detail_shows_live_ner_flash_inside_ner_ctrl(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="detail_ner_ctrl_flash",
    )
    _login(client, fixture.users["pm"])
    detail_url = reverse("meetings:detail", args=[meeting.id])

    response = _post_live(client, meeting, next_url=detail_url, follow=True)
    assert response.status_code == 200
    html = response.content.decode()
    assert "Live NER job queued" in html
    assert 'data-ner-ctrl-msg="1"' in html
    assert 'data-dismiss-ctrl-msg' in html
    assert 'class="ner-ctrl"' in html
    # Not a full-width top banner outside ner-ctrl.
    assert html.index('class="ner-ctrl"') < html.index('data-ner-ctrl-msg="1"')
    assert html.index('data-ner-ctrl-msg="1"') < html.index('class="meet-body"')
    # ner-ctrl flashes stay out of the notifications inbox seed.
    seed_start = html.index('id="django-flash-messages"')
    seed_end = html.index("</script>", seed_start)
    seed_block = html[seed_start:seed_end]
    assert "Live NER job queued" not in seed_block


@pytest.mark.django_db
def test_new_job_allowed_after_terminal_job(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="terminal_then_new",
    )
    _login(client, fixture.users["pm"])

    first, _ = create_queued_ner_job_for_meeting(
        meeting, requested_by=fixture.users["pm"]
    )
    first.mark_succeeded()

    response = _post_live(client, meeting)
    assert response.status_code == 302
    assert NerRunJob.objects.filter(meeting=meeting).count() == 2
    active = NerRunJob.objects.get(
        meeting=meeting,
        status=NerRunJob.Status.QUEUED,
    )
    assert active.id != first.id

    active.mark_failed("Boom", "failed once")
    response = _post_live(client, meeting)
    assert response.status_code == 302
    assert (
        NerRunJob.objects.filter(
            meeting=meeting, status=NerRunJob.Status.QUEUED
        ).count()
        == 1
    )


@pytest.mark.django_db
def test_pipeline_and_detail_show_live_status_without_jsonl_ui(client) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="ui_live_status",
    )
    _login(client, fixture.users["pm"])

    pipeline = client.get(reverse("analysis:pipeline"))
    html = pipeline.content.decode()
    assert "Go to Run live NER" in html
    assert _live_url(meeting.id) not in html
    assert "Advanced: import prediction JSONL" not in html
    assert "Import predictions" not in html
    assert _jsonl_url(meeting.id) not in html
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in html

    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert "Run live NER" in detail
    assert _live_url(meeting.id) in detail
    assert "Advanced: import prediction JSONL" not in detail
    assert _jsonl_url(meeting.id) not in detail
    assert "Generate summaries" not in detail
    assert "Find contradictions" not in detail

    _post_live(client, meeting)
    pipeline_queued = client.get(reverse("analysis:pipeline")).content.decode()
    assert 'data-live-job-status="queued"' in pipeline_queued
    assert 'data-next-step="queued"' in pipeline_queued
    assert f'action="{_live_url(meeting.id)}"' not in pipeline_queued
    assert "Go to Process NER job" not in pipeline_queued
    assert 'data-pipeline-ner-goto="process"' not in pipeline_queued
    assert "Status updates automatically." in pipeline_queued
    assert "The background worker will run this live NER job" in pipeline_queued

    detail_queued = client.get(
        reverse("meetings:detail", args=[meeting.id])
    ).content.decode()
    assert 'data-live-job-status="queued"' in detail_queued
    assert f'action="{_live_url(meeting.id)}"' not in detail_queued
    assert "Process NER job" not in detail_queued
    assert 'data-job-poll="1"' in detail_queued
    assert "job-run" in detail_queued
    assert "is-queued" in detail_queued
    assert "Advanced: import prediction JSONL" not in detail_queued
    assert "Status updates automatically." in detail_queued


@pytest.mark.django_db
def test_worker_runs_web_queued_job(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="web_process_button",
    )
    _login(client, fixture.users["pm"])
    _post_live(client, meeting)
    job = NerRunJob.objects.get(meeting=meeting)
    assert job.status == NerRunJob.Status.QUEUED

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.run_live_ner_for_meeting",
        lambda meeting_arg, **kwargs: (
            MeetingAnalysisState.objects.update_or_create(
                meeting=meeting_arg,
                defaults={"ner_status": MeetingAnalysisState.NerStatus.DONE},
            ),
            _fake_success_result(meeting_arg),
        )[1],
    )

    out = StringIO()
    call_command("run_db_job_worker", once=True, stdout=out, stderr=StringIO())
    assert "succeeded" in out.getvalue().lower()

    job.refresh_from_db()
    assert job.status == NerRunJob.Status.SUCCEEDED
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status in {
        MeetingAnalysisState.NerStatus.REVIEW,
        MeetingAnalysisState.NerStatus.DONE,
    }

    detail_url = reverse("meetings:detail", args=[meeting.id])
    html = client.get(detail_url).content.decode()
    assert "Process NER job" not in html
    assert 'data-live-ner-action="1"' in html or "Rerun live NER" in html


@pytest.mark.django_db
def test_web_created_job_processed_by_run_ner_jobs(client, monkeypatch) -> None:
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="web_to_runner",
    )
    _login(client, fixture.users["pm"])
    _post_live(client, meeting)

    job = NerRunJob.objects.get(meeting=meeting)
    assert job.status == NerRunJob.Status.QUEUED

    def _fake_executor(meeting_arg, **kwargs):
        assert meeting_arg.id == meeting.id
        assert kwargs.get("allow_running") is True
        MeetingAnalysisState.objects.update_or_create(
            meeting=meeting,
            defaults={"ner_status": MeetingAnalysisState.NerStatus.DONE},
        )
        return _fake_success_result(meeting)

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.run_live_ner_for_meeting",
        _fake_executor,
    )

    out = StringIO()
    call_command("run_ner_jobs", once=True, stdout=out, stderr=StringIO())
    assert "succeeded" in out.getvalue().lower() or "Succeeded" in out.getvalue()

    job.refresh_from_db()
    assert job.status == NerRunJob.Status.SUCCEEDED
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE


@pytest.mark.django_db
def test_web_created_job_persists_mentions_and_readiness(client, monkeypatch) -> None:
    """Acceptance: web queue -> run_ner_jobs -> EntityMention + review/export readiness."""
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="web_mentions_ready",
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    _login(client, fixture.users["pm"])
    _post_live(client, meeting)

    job = NerRunJob.objects.get(meeting=meeting)
    assert job.status == NerRunJob.Status.QUEUED

    def _fake_executor(meeting_arg, **kwargs):
        assert meeting_arg.id == meeting.id
        assert kwargs.get("allow_running") is True
        EntityMention.objects.create(
            meeting=meeting,
            speaker_turn=turn,
            meeting_speaker=turn.meeting_speaker,
            mention_text="CRM",
            normalized_text="CRM",
            category=EntityCategory.SYSTEM,
            pipeline_version=kwargs.get("pipeline_version") or "web-live-ner-v1",
            model_id="fake-model",
            confidence=0.42,
            needs_human_review=True,
            adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
            is_gold=False,
            canonical_name_hint="Bitrix24",
            context_evidence="web live ner acceptance",
        )
        finish_ner_run(meeting, success=True)
        return _fake_success_result(meeting)

    monkeypatch.setattr(
        "apps.analysis.ner_job_runner.run_live_ner_for_meeting",
        _fake_executor,
    )

    out = StringIO()
    call_command("run_ner_jobs", once=True, stdout=out, stderr=StringIO())
    assert "succeeded" in out.getvalue().lower()

    job.refresh_from_db()
    meeting.analysis_state.refresh_from_db()
    mentions = EntityMention.objects.filter(meeting=meeting, is_gold=False)
    assert job.status == NerRunJob.Status.SUCCEEDED
    assert mentions.count() == 1
    assert mentions.filter(needs_human_review=True).exists()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW
    assert is_meeting_ready_for_review(meeting)
    assert is_meeting_ml_export_ready(meeting)

    review_response = client.get(
        reverse("analysis:review_queue"),
        {"meeting": str(meeting.id), "scope": "review"},
    )
    assert review_response.status_code == 200
    assert "CRM" in review_response.content.decode()

    pipeline = client.get(reverse("analysis:pipeline")).content.decode()
    assert 'data-live-job-status="succeeded"' in pipeline or "Succeeded" in pipeline
    assert "Review" in pipeline or "review" in pipeline.lower()
    assert "Review mentions" in pipeline or 'data-next-step="review"' in pipeline
    assert "Export ready" in pipeline or "Go to Rerun live NER" in pipeline
    assert "Go to Rerun live NER" in pipeline
    assert 'data-live-ner-rerun-warning="1"' not in pipeline
    assert "Advanced: import prediction JSONL" not in pipeline
    assert f'{reverse("meetings:detail", args=[meeting.id])}#ner-ctrl' in pipeline

    detail = client.get(reverse("meetings:detail", args=[meeting.id])).content.decode()
    assert 'data-live-ner-rerun-warning="1"' in detail
    assert "Advanced: import prediction JSONL" not in detail
    assert reverse("analysis:start_live_meeting_ner", args=[meeting.id]) in detail
    assert reverse("analysis:run_meeting_ner", args=[meeting.id]) not in detail

@pytest.mark.django_db
def test_failed_live_job_error_is_sanitized_in_ui(client) -> None:
    """Failed NerRunJob surfaces sanitized error text in Pipeline and meeting detail."""
    fixture = build_permission_matrix_fixture()
    meeting = _import_transcript(
        project=fixture.project.name,
        sample_id="web_fail_sanitize",
    )
    _login(client, fixture.users["pm"])

    job, created = create_queued_ner_job_for_meeting(
        meeting, requested_by=fixture.users["pm"]
    )
    assert created is True
    raw = "Writer failed reading /home/user/secret/model.bin"
    job.mark_failed("LiveNerExecutorError", raw)
    job.refresh_from_db()

    assert job.status == NerRunJob.Status.FAILED
    assert "/Users/" not in job.error_message
    assert "[path]" in job.error_message
    assert "/home/user/secret/model.bin" in (
        job.metadata.get("raw_error_message") or ""
    )

    pipeline = client.get(reverse("analysis:pipeline")).content.decode()
    assert 'data-live-job-error="1"' in pipeline
    assert "/Users/" not in pipeline
    assert "secret/model.bin" not in pipeline
    assert "[path]" in pipeline

    detail = client.get(
        reverse("meetings:detail", args=[meeting.id])
    ).content.decode()
    assert 'data-live-job-error="1"' in detail
    assert "/Users/" not in detail
    assert "secret/model.bin" not in detail
    assert "[path]" in detail
