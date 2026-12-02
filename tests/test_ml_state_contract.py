"""Focused tests for the Day 6–7 ML state contract."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.analysis.models import (
    EntityCategory,
    EntityMention,
    MeetingAnalysisState,
    NerRunHistory,
)
from apps.analysis.services import (
    is_meeting_ml_export_ready,
    is_meeting_ready_for_export,
    is_meeting_ready_for_review,
    mark_ner_failed,
    mark_ner_pending_for_transcript_import,
    mark_ner_running,
    recompute_meeting_ner_status,
    record_gold_import_metadata,
    sanitize_ner_error_message,
)
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting
from apps.projects.models import Project

SAMPLE_PATH = Path("tests/fixtures/samples/Demo_meeting.json")


def _call_command(name: str, *args: object, **options: object) -> None:
    call_command(name, *args, stdout=StringIO(), stderr=StringIO(), **options)


def _import_transcript(**options: object) -> Meeting:
    _call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        project="ML Contract Project",
        **options,
    )
    return Meeting.objects.get(sample_id="demo_meeting")


def _write_prediction(path: Path, turn_id: str, **overrides: object) -> None:
    row = {
        "sample_id": "demo_meeting",
        "turn_id": turn_id,
        "mention_text": "CRM",
        "normalized_name": "CRM",
        "canonical_name_hint": "Bitrix24",
        "category": "system",
        "confidence": 0.95,
        "model_id": "contract-model",
    }
    row.update(overrides)
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")


@pytest.mark.django_db
def test_transcript_import_resets_to_pending_with_metadata() -> None:
    meeting = _import_transcript()
    state = meeting.analysis_state
    assert state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    assert state.error_code == ""
    assert state.error_message == ""
    assert state.metadata.get("reset_reason") == "transcript_import"
    assert state.metadata.get("last_transcript_import_at")


@pytest.mark.django_db
def test_helpers_mark_running_failed_and_recompute(tmp_path: Path) -> None:
    meeting = _import_transcript()
    mark_ner_running(
        meeting,
        pipeline_version="helper-v1",
        model_id="m1",
        review_threshold=0.8,
    )
    state = meeting.analysis_state
    state.refresh_from_db()
    assert state.ner_status == MeetingAnalysisState.NerStatus.RUNNING
    assert state.pipeline_version == "helper-v1"
    assert state.model_id == "m1"
    assert state.review_threshold == 0.8
    assert state.started_at is not None
    assert state.completed_at is None
    assert state.error_code == ""
    assert state.metadata.get("latest_pipeline_version") == "helper-v1"

    mark_ner_failed(meeting, "NER_FAILED", message="boom")
    state.refresh_from_db()
    assert state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert state.error_code == "NER_FAILED"
    assert state.error_message == "boom"
    assert state.completed_at is not None
    assert not is_meeting_ready_for_review(meeting)
    assert not is_meeting_ml_export_ready(meeting)

    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="CRM",
        normalized_text="CRM",
        category=EntityCategory.SYSTEM,
        needs_human_review=True,
        confidence=0.2,
    )
    recompute_meeting_ner_status(meeting)
    state.refresh_from_db()
    assert state.ner_status == MeetingAnalysisState.NerStatus.REVIEW
    assert state.error_code == ""
    assert is_meeting_ready_for_review(meeting)
    assert is_meeting_ml_export_ready(meeting)


@pytest.mark.django_db
def test_ner_import_success_to_done_and_review(tmp_path: Path) -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    done_path = tmp_path / "done.jsonl"
    _write_prediction(done_path, turn.source_turn_id, confidence=0.95)

    _call_command(
        "import_ner_predictions",
        str(done_path),
        pipeline_version="contract-done",
        review_threshold=0.7,
    )
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE
    assert is_meeting_ml_export_ready(meeting)
    assert not is_meeting_ready_for_review(meeting)

    review_path = tmp_path / "review.jsonl"
    _write_prediction(review_path, turn.source_turn_id, confidence=0.1)
    _call_command(
        "import_ner_predictions",
        str(review_path),
        pipeline_version="contract-review",
        review_threshold=0.7,
    )
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW
    assert is_meeting_ready_for_review(meeting)


@pytest.mark.django_db
def test_ner_import_failure_never_leaves_running(tmp_path: Path) -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    bad_path = tmp_path / "bad.jsonl"
    _write_prediction(bad_path, turn.source_turn_id, category="surprise")

    with pytest.raises(CommandError, match="Unknown entity category"):
        _call_command("import_ner_predictions", str(bad_path), pipeline_version="bad")

    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert meeting.analysis_state.ner_status != MeetingAnalysisState.NerStatus.RUNNING
    assert meeting.analysis_state.error_code == "NerRunError"
    assert meeting.analysis_state.error_message
    assert not is_meeting_ml_export_ready(meeting)


@pytest.mark.django_db
def test_ner_reimport_supersedes_non_gold_and_preserves_gold(tmp_path: Path) -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    gold = EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="gold CRM",
        normalized_text="gold CRM",
        category=EntityCategory.SYSTEM,
        pipeline_version="contract-rerun",
        is_gold=True,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
        confidence=1.0,
    )
    path = tmp_path / "rerun.jsonl"
    _write_prediction(path, turn.source_turn_id, confidence=0.91)

    _call_command(
        "import_ner_predictions",
        str(path),
        pipeline_version="contract-rerun",
    )
    first = EntityMention.objects.get(
        meeting=meeting,
        pipeline_version="contract-rerun",
        is_gold=False,
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )

    _call_command(
        "import_ner_predictions",
        str(path),
        pipeline_version="contract-rerun",
    )
    gold.refresh_from_db()

    assert not EntityMention.objects.filter(id=first.id).exists()
    history = NerRunHistory.objects.get(meeting=meeting)
    assert history.reason == "superseded_by_reimport"
    assert history.pipeline_version == "contract-rerun"
    assert gold.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert gold.is_gold is True
    assert (
        EntityMention.objects.filter(
            meeting=meeting,
            pipeline_version="contract-rerun",
            is_gold=False,
            adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
        ).count()
        == 1
    )


@pytest.mark.django_db
def test_transcript_force_reimport_resets_status_to_pending() -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="blocking",
        normalized_text="blocking",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )
    MeetingAnalysisState.objects.filter(meeting=meeting).update(
        ner_status=MeetingAnalysisState.NerStatus.REVIEW,
        error_code="OLD",
        error_message="stale",
    )

    with pytest.raises(CommandError, match="Transcript re-import would detach"):
        _import_transcript()

    _import_transcript(force=True)
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    assert meeting.analysis_state.error_code == ""
    assert meeting.analysis_state.error_message == ""
    assert meeting.analysis_state.metadata.get("reset_reason") == "transcript_import"
    assert (
        EntityMention.objects.filter(meeting=meeting)
        .exclude(adjudication_status=EntityMention.AdjudicationStatus.REJECTED)
        .count()
        == 0
    )


@pytest.mark.django_db
def test_gold_import_does_not_change_ner_status_but_records_metadata() -> None:
    meeting = _import_transcript()
    before = meeting.analysis_state.ner_status
    record_gold_import_metadata(meeting, gold_version="v2", mentions_imported=3)
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == before
    assert meeting.analysis_state.metadata["last_gold_version"] == "v2"
    assert meeting.analysis_state.metadata["last_gold_mentions_imported"] == 3


@pytest.mark.django_db
def test_readiness_helpers_for_pending_running_error_and_scopes() -> None:
    project = Project.objects.create(name="Readiness Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Readiness Meeting",
        sample_id="readiness_1",
    )
    mark_ner_pending_for_transcript_import(meeting)
    assert not is_meeting_ready_for_review(meeting)
    assert not is_meeting_ml_export_ready(meeting)
    assert not is_meeting_ready_for_export(meeting, scope="non_rejected")

    mark_ner_running(meeting, pipeline_version="r1")
    assert not is_meeting_ready_for_review(meeting)
    assert not is_meeting_ml_export_ready(meeting)

    mark_ner_failed(meeting, RuntimeError("failed"))
    assert not is_meeting_ready_for_review(meeting)
    assert not is_meeting_ml_export_ready(meeting)

    EntityMention.objects.create(
        meeting=meeting,
        mention_text="gold",
        normalized_text="gold",
        category=EntityCategory.SYSTEM,
        is_gold=True,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
        needs_human_review=False,
    )
    assert is_meeting_ready_for_export(meeting, scope="gold_only")
    assert is_meeting_ready_for_export(meeting, scope="approved")
    assert not is_meeting_ready_for_export(meeting, scope="non_rejected")


@pytest.mark.django_db
def test_recompute_moves_review_to_done_when_mentions_cleared() -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    mention = EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="to review",
        normalized_text="to review",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )
    recompute_meeting_ner_status(meeting)
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW

    mention.needs_human_review = False
    mention.adjudication_status = EntityMention.AdjudicationStatus.APPROVED
    mention.save(update_fields=["needs_human_review", "adjudication_status", "updated_at"])
    recompute_meeting_ner_status(meeting)
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE
    assert not is_meeting_ready_for_review(meeting)
    assert is_meeting_ml_export_ready(meeting)


def test_sanitize_ner_error_message_redacts_paths_and_truncates() -> None:
    raw = (
        "Failed reading /home/user/secret/payload.json "
        "and C:\\data\\leak.jsonl\nwith nested details " + ("x" * 300)
    )
    safe = sanitize_ner_error_message(raw)
    assert "/Users/" not in safe
    assert "C:\\data" not in safe
    assert "[path]" in safe
    assert "\n" not in safe
    assert len(safe) <= 240
    assert safe.endswith("…")


@pytest.mark.django_db
def test_mark_ner_failed_stores_sanitized_message_and_raw_metadata() -> None:
    meeting = _import_transcript()
    mark_ner_failed(
        meeting,
        RuntimeError("boom at /home/user/Projects/leak.json"),
    )
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert meeting.analysis_state.error_code == "RuntimeError"
    assert "/Users/" not in meeting.analysis_state.error_message
    assert "[path]" in meeting.analysis_state.error_message
    assert "/home/user/Projects/leak.json" in (
        meeting.analysis_state.metadata.get("raw_error_message") or ""
    )


@pytest.mark.django_db
def test_cross_version_ner_import_supersedes_previous_active_run(tmp_path: Path) -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    gold = EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="gold CRM",
        normalized_text="gold CRM",
        category=EntityCategory.SYSTEM,
        pipeline_version="v1",
        is_gold=True,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
        confidence=1.0,
    )
    v1_path = tmp_path / "v1.jsonl"
    v2_path = tmp_path / "v2.jsonl"
    _write_prediction(v1_path, turn.source_turn_id, confidence=0.95, mention_text="CRM v1")
    _write_prediction(v2_path, turn.source_turn_id, confidence=0.2, mention_text="CRM v2")

    _call_command("import_ner_predictions", str(v1_path), pipeline_version="v1")
    v1_mention = EntityMention.objects.get(
        meeting=meeting,
        pipeline_version="v1",
        is_gold=False,
        mention_text="CRM v1",
    )
    assert v1_mention.adjudication_status == EntityMention.AdjudicationStatus.DRAFT

    _call_command("import_ner_predictions", str(v2_path), pipeline_version="v2")
    gold.refresh_from_db()
    v2_mention = EntityMention.objects.get(
        meeting=meeting,
        pipeline_version="v2",
        is_gold=False,
        mention_text="CRM v2",
    )

    assert not EntityMention.objects.filter(id=v1_mention.id).exists()
    history = NerRunHistory.objects.get(meeting=meeting)
    assert history.reason == "superseded_by_new_pipeline_version"
    assert history.pipeline_version == "v1"
    assert gold.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert gold.is_gold is True
    assert v2_mention.adjudication_status == EntityMention.AdjudicationStatus.DRAFT
    assert (
        EntityMention.objects.filter(meeting=meeting, is_gold=False)
        .exclude(adjudication_status=EntityMention.AdjudicationStatus.REJECTED)
        .count()
        == 1
    )

    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.pipeline_version == "v2"
    assert meeting.analysis_state.metadata.get("latest_pipeline_version") == "v2"
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW
    assert is_meeting_ready_for_review(meeting)
    assert is_meeting_ml_export_ready(meeting)


def test_ml_state_contract_doc_covers_statuses_and_helpers() -> None:
    doc = Path("docs/contracts/ml_state_contract.md").read_text(encoding="utf-8")
    for value, _label in MeetingAnalysisState.NerStatus.choices:
        assert f"`{value}`" in doc
    for helper_name in (
        "mark_ner_running",
        "mark_ner_failed",
        "recompute_meeting_ner_status",
        "supersede_active_non_gold_mentions",
        "sanitize_ner_error_message",
        "NerRunHistory",
        "prune_superseded_ner_history",
    ):
        assert helper_name in doc
    runner_doc = Path("docs/contracts/ml_runner_interface.md").read_text(encoding="utf-8")
    assert "start_ner_run" in runner_doc
    assert "finish_ner_run" in runner_doc
    assert "apps/analysis/ner_runner.py" in runner_doc
    assert "run_local_ner_for_meeting" in runner_doc
    assert "Celery" in runner_doc
