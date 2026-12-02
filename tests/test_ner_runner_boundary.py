"""Focused tests for the synchronous NER runner boundary."""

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
from apps.analysis.ner_runner import (
    NerRunAlreadyRunningError,
    NerRunError,
    load_ner_predictions_from_jsonl,
    resolve_meeting_for_predictions,
    run_local_ner_for_meeting,
    run_ner_predictions_for_meeting,
)
from apps.analysis.services import (
    is_meeting_ml_export_ready,
    is_meeting_ready_for_review,
    mark_ner_running,
)
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting

SAMPLE_PATH = Path("tests/fixtures/samples/Demo_meeting.json")


def _call_command(name: str, *args: object, **options: object) -> None:
    call_command(name, *args, stdout=StringIO(), stderr=StringIO(), **options)


def _import_transcript(**options: object) -> Meeting:
    options.setdefault("project", "NER Runner Project")
    sample_id = str(options.get("sample_id") or "demo_meeting")
    _call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        **options,
    )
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
        "model_id": "runner-model",
    }
    row.update(overrides)
    return row


def _write_prediction(path: Path, turn_id: str, **overrides: object) -> None:
    path.write_text(
        json.dumps(_prediction_row(turn_id, **overrides), ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


@pytest.mark.django_db
def test_service_import_pending_to_done() -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None

    result = run_ner_predictions_for_meeting(
        meeting,
        [_prediction_row(turn.source_turn_id, confidence=0.95)],
        pipeline_version="runner-done",
        review_threshold=0.7,
    )

    meeting.analysis_state.refresh_from_db()
    assert result.mentions_created == 1
    assert result.turns_matched == 1
    assert result.pipeline_version == "runner-done"
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE
    assert is_meeting_ml_export_ready(meeting)
    assert not is_meeting_ready_for_review(meeting)


@pytest.mark.django_db
def test_service_import_pending_to_review() -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None

    result = run_ner_predictions_for_meeting(
        meeting,
        [_prediction_row(turn.source_turn_id, confidence=0.1)],
        pipeline_version="runner-review",
        review_threshold=0.7,
    )

    meeting.analysis_state.refresh_from_db()
    assert result.mentions_created == 1
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW
    assert is_meeting_ready_for_review(meeting)
    assert is_meeting_ml_export_ready(meeting)


@pytest.mark.django_db
def test_service_failure_never_leaves_running_and_sanitizes_error() -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None

    with pytest.raises(NerRunError, match="Unknown entity category"):
        run_ner_predictions_for_meeting(
            meeting,
            [
                _prediction_row(
                    turn.source_turn_id,
                    category="surprise",
                )
            ],
            pipeline_version="runner-bad",
        )

    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert meeting.analysis_state.ner_status != MeetingAnalysisState.NerStatus.RUNNING
    assert meeting.analysis_state.error_code == "NerRunError"
    assert meeting.analysis_state.error_message
    assert "/Users/" not in meeting.analysis_state.error_message
    assert not is_meeting_ml_export_ready(meeting)


@pytest.mark.django_db
def test_same_version_rerun_supersedes_non_gold_and_preserves_gold() -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    gold = EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="gold CRM",
        normalized_text="gold CRM",
        category=EntityCategory.SYSTEM,
        pipeline_version="runner-rerun",
        is_gold=True,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
        confidence=1.0,
    )

    first = run_ner_predictions_for_meeting(
        meeting,
        [_prediction_row(turn.source_turn_id, confidence=0.91)],
        pipeline_version="runner-rerun",
    )
    first_mention = EntityMention.objects.get(
        meeting=meeting,
        pipeline_version="runner-rerun",
        is_gold=False,
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )
    assert first.mentions_created == 1

    run_ner_predictions_for_meeting(
        meeting,
        [_prediction_row(turn.source_turn_id, confidence=0.92)],
        pipeline_version="runner-rerun",
    )
    gold.refresh_from_db()

    assert not EntityMention.objects.filter(id=first_mention.id).exists()
    history = NerRunHistory.objects.get(meeting=meeting)
    assert history.reason == "superseded_by_reimport"
    assert history.pipeline_version == "runner-rerun"
    assert gold.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert gold.is_gold is True
    assert (
        EntityMention.objects.filter(
            meeting=meeting,
            pipeline_version="runner-rerun",
            is_gold=False,
            adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
        ).count()
        == 1
    )


@pytest.mark.django_db
def test_cross_version_rerun_uses_new_pipeline_version_reason() -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None

    run_ner_predictions_for_meeting(
        meeting,
        [_prediction_row(turn.source_turn_id, confidence=0.9)],
        pipeline_version="v1",
    )
    old = EntityMention.objects.get(
        meeting=meeting,
        pipeline_version="v1",
        is_gold=False,
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )

    run_ner_predictions_for_meeting(
        meeting,
        [
            _prediction_row(
                turn.source_turn_id,
                confidence=0.2,
                needs_human_review=True,
            )
        ],
        pipeline_version="v2",
    )

    assert not EntityMention.objects.filter(id=old.id).exists()
    history = NerRunHistory.objects.get(meeting=meeting)
    assert history.reason == "superseded_by_new_pipeline_version"
    assert history.pipeline_version == "v1"
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.pipeline_version == "v2"
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW


@pytest.mark.django_db
def test_already_running_rejects_duplicate_launch() -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    mark_ner_running(meeting, pipeline_version="in-flight", model_id="x")

    with pytest.raises(NerRunAlreadyRunningError, match="already in progress"):
        run_ner_predictions_for_meeting(
            meeting,
            [_prediction_row(turn.source_turn_id)],
            pipeline_version="duplicate",
        )

    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.RUNNING
    assert (
        EntityMention.objects.filter(meeting=meeting, pipeline_version="duplicate").count()
        == 0
    )


@pytest.mark.django_db
def test_unmatched_turn_ids_and_empty_predictions_behave_as_before(tmp_path: Path) -> None:
    meeting = _import_transcript()

    with pytest.raises(NerRunError, match="No SpeakerTurn rows matched"):
        run_ner_predictions_for_meeting(
            meeting,
            [_prediction_row("missing-turn-id")],
            pipeline_version="unmatched",
        )
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.ERROR

    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("", encoding="utf-8")
    assert load_ner_predictions_from_jsonl(empty_path) == []

    with pytest.raises(NerRunError, match="No predictions found in source"):
        run_local_ner_for_meeting(
            meeting,
            prediction_source=empty_path,
            pipeline_version="empty",
        )


@pytest.mark.django_db
def test_cli_and_service_imports_are_equivalent(tmp_path: Path) -> None:
    service_meeting = _import_transcript(project="Service Equiv")
    # Use a distinct project/sample by reimporting under another project name.
    _call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        project="CLI Equiv",
        sample_id="demo_meeting_cli",
        meeting_title="Purchase CLI",
    )
    cli_meeting = Meeting.objects.get(sample_id="demo_meeting_cli")

    service_turn = SpeakerTurn.objects.filter(meeting=service_meeting).first()
    cli_turn = SpeakerTurn.objects.filter(meeting=cli_meeting).first()
    assert service_turn is not None and cli_turn is not None

    service_path = tmp_path / "service.jsonl"
    cli_path = tmp_path / "cli.jsonl"
    _write_prediction(service_path, service_turn.source_turn_id, confidence=0.88)
    cli_path.write_text(
        json.dumps(
            _prediction_row(
                cli_turn.source_turn_id,
                sample_id="demo_meeting_cli",
                confidence=0.88,
            ),
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    service_result = run_local_ner_for_meeting(
        service_meeting,
        prediction_source=service_path,
        pipeline_version="equiv-v1",
        review_threshold=0.7,
    )
    _call_command(
        "import_ner_predictions",
        str(cli_path),
        pipeline_version="equiv-v1",
        review_threshold=0.7,
    )

    service_meeting.analysis_state.refresh_from_db()
    cli_meeting.analysis_state.refresh_from_db()

    assert service_result.mentions_created == 1
    assert (
        EntityMention.objects.filter(
            meeting=service_meeting,
            pipeline_version="equiv-v1",
            is_gold=False,
        ).count()
        == 1
    )
    assert (
        EntityMention.objects.filter(
            meeting=cli_meeting,
            pipeline_version="equiv-v1",
            is_gold=False,
        ).count()
        == 1
    )
    assert (
        service_meeting.analysis_state.ner_status
        == cli_meeting.analysis_state.ner_status
        == MeetingAnalysisState.NerStatus.DONE
    )
    assert service_meeting.analysis_state.pipeline_version == "equiv-v1"
    assert cli_meeting.analysis_state.pipeline_version == "equiv-v1"


@pytest.mark.django_db
def test_cli_maps_domain_errors_to_command_error(tmp_path: Path) -> None:
    meeting = _import_transcript()
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    bad_path = tmp_path / "bad.jsonl"
    _write_prediction(bad_path, turn.source_turn_id, category="surprise")

    with pytest.raises(CommandError, match="Unknown entity category"):
        _call_command("import_ner_predictions", str(bad_path), pipeline_version="cli-bad")

    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert meeting.analysis_state.error_code == "NerRunError"


@pytest.mark.django_db
def test_resolve_meeting_by_sample_id() -> None:
    meeting = _import_transcript()
    resolved = resolve_meeting_for_predictions(
        [{"sample_id": "demo_meeting"}],
    )
    assert resolved.meeting.id == meeting.id
    assert resolved.match_method == "sample_id"


def test_runner_docs_point_to_service_boundary() -> None:
    runner_doc = Path("docs/contracts/ml_runner_interface.md").read_text(encoding="utf-8")
    state_doc = Path("docs/contracts/ml_state_contract.md").read_text(encoding="utf-8")
    assert "apps/analysis/ner_runner.py" in runner_doc
    assert "run_ner_predictions_for_meeting" in runner_doc
    assert "NerRunAlreadyRunningError" in runner_doc
    assert "apps/analysis/ner_runner.py" in state_doc
    assert "NerRunAlreadyRunningError" in state_doc
