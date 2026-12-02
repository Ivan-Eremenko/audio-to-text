"""Integration tests for transcript/gold management command round-trips."""

from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.contrib.auth import get_user_model
from django.urls import reverse

from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    EntityMentionEvent,
    MeetingAnalysisState,
    NerRunHistory,
)
from apps.diarization.models import (
    DiarizationRun,
    SpeakerTurn,
    SpeakerTurnSegment,
    TranscriptSegment,
)
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project, ProjectMembership

SAMPLE_PATH = Path("tests/fixtures/samples/Demo_meeting.json")
GOLD_PATH = Path("tests/fixtures/ner_gold/demo_meeting_mentions.jsonl")


def _call_command(name: str, *args: object, **options: object) -> None:
    call_command(name, *args, stdout=StringIO(), stderr=StringIO(), **options)


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _gold_key(row: dict[str, object]) -> tuple[object, ...]:
    canonical_name = (
        row.get("canonical_name")
        or row.get("normalized_name")
        or row.get("mention_text")
    )
    return (
        row.get("sample_id"),
        row.get("turn_id"),
        row.get("mention_text"),
        row.get("normalized_name"),
        row.get("category"),
        canonical_name,
    )


def _export_key(row: dict[str, object]) -> tuple[object, ...]:
    return (
        row.get("sample_id"),
        row.get("turn_id"),
        row.get("mention_text"),
        row.get("normalized_name"),
        row.get("category"),
        row.get("canonical_name"),
    )


def _import_transcript() -> None:
    _call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        project="Round Trip Test Project",
    )


def _grant_project_access(user, meeting: Meeting) -> None:
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )


@pytest.mark.django_db
def test_management_commands_roundtrip_gold_export(tmp_path: Path) -> None:
    _import_transcript()

    meeting = Meeting.objects.get(sample_id="demo_meeting")
    assert meeting.title == "Demo_meeting"
    assert SpeakerTurn.objects.filter(meeting=meeting).exists()

    _call_command("import_gold_annotations", str(GOLD_PATH), gold_version="v2")

    output_path = tmp_path / "export.jsonl"
    _call_command(
        "export_entity_dataset",
        samples=["demo_meeting"],
        gold_only=True,
        output=str(output_path),
    )

    gold_rows = _load_jsonl(GOLD_PATH)
    exported_rows = _load_jsonl(output_path)

    assert len(exported_rows) == len(gold_rows)
    assert {_export_key(row) for row in exported_rows} == {
        _gold_key(row) for row in gold_rows
    }

    csv_path = tmp_path / "export.csv"
    _call_command(
        "export_entity_dataset",
        samples=["demo_meeting"],
        gold_only=True,
        format="csv",
        output=str(csv_path),
    )
    csv_text = csv_path.read_text(encoding="utf-8")
    assert "mention_text" in csv_text.splitlines()[0]
    assert gold_rows[0]["mention_text"] in csv_text


@pytest.mark.django_db
def test_week4_roundtrip_web_workflow(client, tmp_path: Path) -> None:
    user = get_user_model().objects.create_user(
        email="roundtrip@example.com",
        password="password",
    )
    client.force_login(user)

    _import_transcript()
    meeting = Meeting.objects.get(sample_id="demo_meeting")
    assert meeting.title == "Demo_meeting"
    _grant_project_access(user, meeting)
    meeting_speaker = MeetingSpeaker.objects.filter(meeting=meeting).first()
    assert meeting_speaker is not None
    assert meeting_speaker.speaker is not None
    turn = SpeakerTurn.objects.filter(meeting=meeting).order_by("start_s").first()
    assert turn is not None

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    list_content = list_response.content.decode()
    assert "Demo_meeting" in list_content
    assert "demo_meeting" in list_content
    assert "Export selected" in list_content
    assert "Export Review" not in list_content
    assert 'title="Identify speakers"' in list_content
    assert reverse("meetings:detail", args=[meeting.id]) in list_content

    detail_before_gold = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert detail_before_gold.status_code == 200
    detail_before_content = detail_before_gold.content.decode()
    assert turn.source_turn_id in detail_before_content
    assert "Identify speakers" in detail_before_content
    assert 'data-entity-search' in detail_before_content
    assert 'data-transcript-search' in detail_before_content
    assert 'class="transcript-body"' in detail_before_content

    speakers_get = client.get(reverse("meetings:speakers", args=[meeting.id]))
    assert speakers_get.status_code == 200
    speakers_content = speakers_get.content.decode()
    assert meeting_speaker.local_label in speakers_content
    assert "Save identity" in speakers_content
    assert 'name="meeting_speaker_id"' in speakers_content

    speaker_response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "speaker_id": str(meeting_speaker.speaker_id),
        },
    )
    meeting_speaker.refresh_from_db()
    assert speaker_response.status_code == 302
    assert meeting_speaker.is_identified is True

    _call_command("import_gold_annotations", str(GOLD_PATH), gold_version="v2")
    mention = (
        EntityMention.objects.filter(meeting=meeting, is_gold=True)
        .select_related("entity")
        .order_by("created_at")
        .first()
    )
    assert mention is not None
    assert mention.entity_id is not None

    detail_after_gold = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert detail_after_gold.status_code == 200
    detail_after_content = detail_after_gold.content.decode()
    assert mention.mention_text in detail_after_content or (
        mention.entity and mention.entity.canonical_name in detail_after_content
    )
    assert 'data-entity-key="' in detail_after_content
    assert "Identify speakers" in detail_after_content

    # Gold imports as already approved; put one mention back into review for the queue path.
    review_mention = (
        EntityMention.objects.filter(meeting=meeting, is_gold=True)
        .exclude(id=mention.id)
        .order_by("created_at")
        .first()
    )
    assert review_mention is not None
    review_mention.needs_human_review = True
    review_mention.adjudication_status = EntityMention.AdjudicationStatus.DRAFT
    review_mention.save(
        update_fields=["needs_human_review", "adjudication_status", "updated_at"]
    )

    review_response = client.get(
        reverse("analysis:review_queue"),
        {"meeting": str(meeting.id), "scope": "review"},
    )
    assert review_response.status_code == 200
    review_content = review_response.content.decode()
    assert review_mention.mention_text in review_content
    assert "Bulk Approve" in review_content
    assert 'name="mention_ids"' in review_content
    assert f'value="{meeting.id}"' in review_content or str(meeting.id) in review_content
    assert "Gold" in review_content

    all_scope_response = client.get(
        reverse("analysis:review_queue"),
        {"meeting": str(meeting.id), "scope": "all"},
    )
    assert all_scope_response.status_code == 200
    assert mention.mention_text in all_scope_response.content.decode()

    approve_response = client.post(
        reverse("analysis:mention_action", args=[review_mention.id, "approve"]),
        HTTP_HX_REQUEST="true",
    )
    review_mention.refresh_from_db()
    assert approve_response.status_code == 200
    assert review_mention.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert review_mention.needs_human_review is False
    assert "Approved" in approve_response.content.decode()
    assert EntityMentionEvent.objects.filter(
        mention=review_mention,
        event_type=EntityMentionEvent.EventType.APPROVED,
        actor_user=user,
    ).exists()

    edit_response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "mention_text": mention.mention_text,
            "normalized_text": mention.normalized_text,
            "category": mention.category,
            "entity_id": str(mention.entity_id),
            "adjudication_status": EntityMention.AdjudicationStatus.APPROVED,
        },
    )
    mention.refresh_from_db()
    assert edit_response.status_code == 302
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert EntityMentionEvent.objects.filter(mention=mention).exists()

    detail_after_review = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert detail_after_review.status_code == 200
    detail_history = detail_after_review.content.decode()
    assert "Approved" in detail_history
    assert user.email in detail_history

    entity_name = mention.entity.canonical_name
    dictionary_response = client.get(
        reverse("analysis:entity_dictionary"),
        {"q": entity_name, "category": mention.category, "sort": "canonical_name"},
    )
    assert dictionary_response.status_code == 200
    dictionary_content = dictionary_response.content.decode()
    assert entity_name in dictionary_content
    assert "entity-dict-row" in dictionary_content
    assert 'id="entity-meetings-panel"' in dictionary_content

    meetings_panel = client.get(
        reverse("analysis:entity_meetings", args=[mention.entity_id]),
        HTTP_HX_REQUEST="true",
    )
    assert meetings_panel.status_code == 200
    panel_content = meetings_panel.content.decode()
    assert 'data-entity-meetings-panel' in panel_content
    assert "Demo_meeting" in panel_content
    assert f"/meetings/{meeting.id}/" in panel_content
    assert "mention=" in panel_content

    web_export = client.get(
        reverse("meetings:export", args=[meeting.id]),
        {"format": "jsonl", "scope": "gold_only"},
    )
    assert web_export.status_code == 200
    assert "application/x-ndjson" in web_export["Content-Type"]
    assert "attachment;" in web_export["Content-Disposition"]
    assert "gold_only" in web_export["Content-Disposition"]

    output_path = tmp_path / "web-export.jsonl"
    output_path.write_bytes(web_export.content)
    exported_rows = _load_jsonl(output_path)
    gold_rows = _load_jsonl(GOLD_PATH)
    assert len(exported_rows) == len(gold_rows)
    assert {_export_key(row) for row in exported_rows} == {
        _gold_key(row) for row in gold_rows
    }

    bulk_export = client.post(
        reverse("meetings:bulk_export"),
        {
            "meeting_ids": [str(meeting.id)],
            "format": "csv",
            "scope": "gold_only",
        },
    )
    assert bulk_export.status_code == 200
    assert "text/csv" in bulk_export["Content-Type"]
    assert "attachment;" in bulk_export["Content-Disposition"]
    assert "meetings-entities-gold_only.csv" in bulk_export["Content-Disposition"]
    bulk_csv = bulk_export.content.decode()
    assert "mention_text" in bulk_csv.splitlines()[0]
    assert gold_rows[0]["mention_text"] in bulk_csv


@pytest.mark.django_db
def test_import_transcript_json_is_idempotent() -> None:
    _import_transcript()
    first_counts = {
        "projects": Project.objects.count(),
        "meetings": Meeting.objects.count(),
        "speakers": Speaker.objects.count(),
        "meeting_speakers": MeetingSpeaker.objects.count(),
        "diarization_runs": DiarizationRun.objects.count(),
        "segments": TranscriptSegment.objects.count(),
        "turns": SpeakerTurn.objects.count(),
        "turn_segments": SpeakerTurnSegment.objects.count(),
    }

    _import_transcript()

    assert {
        "projects": Project.objects.count(),
        "meetings": Meeting.objects.count(),
        "speakers": Speaker.objects.count(),
        "meeting_speakers": MeetingSpeaker.objects.count(),
        "diarization_runs": DiarizationRun.objects.count(),
        "segments": TranscriptSegment.objects.count(),
        "turns": SpeakerTurn.objects.count(),
        "turn_segments": SpeakerTurnSegment.objects.count(),
    } == first_counts


@pytest.mark.django_db
def test_import_gold_annotations_fails_when_no_turns_match(tmp_path: Path) -> None:
    _import_transcript()
    broken_gold = tmp_path / "broken_gold.jsonl"
    broken_gold.write_text(
        json.dumps(
            {
                "sample_id": "demo_meeting",
                "turn_id": "turn_demo_meeting_9999",
                "mention_text": "несуществующая сущность",
                "normalized_name": "Несуществующая сущность",
                "category": "document",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(CommandError, match="No SpeakerTurn rows matched"):
        _call_command("import_gold_annotations", str(broken_gold), gold_version="v2")

    assert EntityMention.objects.count() == 0


@pytest.mark.django_db
def test_import_predictions_links_dictionary_and_preserves_audit_on_reimport(tmp_path: Path) -> None:
    _import_transcript()
    meeting = Meeting.objects.get(sample_id="demo_meeting")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    predictions_path = tmp_path / "predictions.jsonl"
    row = {
        "sample_id": "demo_meeting",
        "turn_id": turn.source_turn_id,
        "mention_text": "CRM",
        "normalized_name": "CRM",
        "canonical_name_hint": "Bitrix24",
        "category": "system",
        "confidence": 0.95,
        "model_id": "test-model",
    }
    predictions_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")

    _call_command(
        "import_ner_predictions",
        str(predictions_path),
        pipeline_version="test-pipeline",
    )
    mention = EntityMention.objects.get(meeting=meeting, pipeline_version="test-pipeline")
    assert mention.entity is not None
    assert mention.entity.canonical_name == "Bitrix24"
    assert EntityDictionary.objects.filter(canonical_name="Bitrix24").exists()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE

    _call_command(
        "import_ner_predictions",
        str(predictions_path),
        pipeline_version="test-pipeline",
    )
    assert not EntityMention.objects.filter(id=mention.id).exists()
    history = NerRunHistory.objects.get(meeting=meeting)
    assert history.pipeline_version == "test-pipeline"
    assert history.reason == "superseded_by_reimport"
    assert EntityMention.objects.filter(
        meeting=meeting,
        pipeline_version="test-pipeline",
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    ).count() == 1
    replacement = EntityMention.objects.get(
        meeting=meeting,
        pipeline_version="test-pipeline",
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )
    assert replacement.entity is not None
    assert replacement.entity.canonical_name == "Bitrix24"


@pytest.mark.django_db
def test_import_predictions_flags_low_confidence_for_review(tmp_path: Path) -> None:
    _import_transcript()
    meeting = Meeting.objects.get(sample_id="demo_meeting")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    predictions_path = tmp_path / "low_confidence_predictions.jsonl"
    predictions_path.write_text(
        json.dumps(
            {
                "sample_id": "demo_meeting",
                "turn_id": turn.source_turn_id,
                "mention_text": "CRM",
                "normalized_name": "CRM",
                "category": "system",
                "confidence": 0.2,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    _call_command(
        "import_ner_predictions",
        str(predictions_path),
        pipeline_version="low-confidence-test",
        review_threshold=0.7,
    )

    mention = EntityMention.objects.get(pipeline_version="low-confidence-test")
    assert mention.needs_human_review is True
    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.REVIEW


@pytest.mark.django_db
def test_import_gold_annotations_creates_dictionary_aliases(tmp_path: Path) -> None:
    _import_transcript()
    meeting = Meeting.objects.get(sample_id="demo_meeting")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None

    gold_row = {
        "sample_id": "demo_meeting",
        "transcript_id": "Demo_meeting",
        "turn_id": turn.source_turn_id,
        "mention_text": "FIFO",
        "normalized_name": "FIFO",
        "canonical_name": "FIFO",
        "category": "constraint",
        "mention_variants": ["FiFo", "фифо"],
    }
    gold_path = tmp_path / "gold_with_variants.jsonl"
    gold_path.write_text(json.dumps(gold_row, ensure_ascii=False) + "\n", encoding="utf-8")

    _call_command("import_gold_annotations", str(gold_path), gold_version="v2")

    entity = EntityDictionary.objects.get(
        canonical_name=gold_row["canonical_name"],
        category=gold_row["category"],
    )
    assert set(gold_row["mention_variants"]).issubset(set(entity.aliases))


@pytest.mark.django_db
def test_import_rejects_unknown_category_and_records_error_state(tmp_path: Path) -> None:
    _import_transcript()
    meeting = Meeting.objects.get(sample_id="demo_meeting")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    predictions_path = tmp_path / "bad_predictions.jsonl"
    predictions_path.write_text(
        json.dumps(
            {
                "sample_id": "demo_meeting",
                "turn_id": turn.source_turn_id,
                "mention_text": "bad",
                "normalized_name": "bad",
                "category": "surprise",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(CommandError, match="Unknown entity category"):
        _call_command("import_ner_predictions", str(predictions_path))

    meeting.analysis_state.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.ERROR
    assert meeting.analysis_state.error_code == "NerRunError"


@pytest.mark.django_db
def test_gold_import_is_idempotent_and_keeps_events() -> None:
    _import_transcript()
    _call_command("import_gold_annotations", str(GOLD_PATH), gold_version="v2")
    first_count = EntityMention.objects.filter(is_gold=True).count()
    first_event_count = EntityMentionEvent.objects.count()

    _call_command("import_gold_annotations", str(GOLD_PATH), gold_version="v2")

    assert EntityMention.objects.filter(is_gold=True).count() == first_count
    assert EntityMentionEvent.objects.count() > first_event_count


@pytest.mark.django_db
def test_transcript_reimport_refuses_existing_review_data() -> None:
    _import_transcript()
    meeting = Meeting.objects.get(sample_id="demo_meeting")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )

    with pytest.raises(CommandError, match="Transcript re-import would detach"):
        _import_transcript()
