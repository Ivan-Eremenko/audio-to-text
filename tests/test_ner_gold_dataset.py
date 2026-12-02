"""Tests for gold NER dataset load/save/validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.contracts.entities import GoldEntityMention
from src.contracts.transcript import MeetingTranscript, TranscriptSegment
from src.datasets.ner_gold import (
    gold_path_for_sample,
    load_gold_mentions,
    save_gold_mentions,
    validate_gold_mentions,
)
from src.datasets.turns import build_speaker_turns


def _minimal_transcript() -> MeetingTranscript:
    return MeetingTranscript(
        transcript_id="demo",
        duration_sec=30.0,
        segments=[
            TranscriptSegment(
                segment_id="0",
                text="Нужно обновить систему документооборота",
                start_time=0.0,
                end_time=5.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="акт сверки формируется автоматически",
                start_time=5.0,
                end_time=10.0,
                speaker_label="Speaker_2",
            ),
        ],
    )


def test_gold_entity_mention_validates_valid_data() -> None:
    mention = GoldEntityMention(
        sample_id="purchase_meeting",
        transcript_id="Purchase_meeting",
        segment_id="1",
        speaker_label="Speaker_2",
        start_time=5.0,
        end_time=10.0,
        mention_text="акт сверки",
        normalized_name="Акт сверки",
        category="document",
    )
    assert mention.category == "document"


def test_gold_entity_mention_rejects_invalid_category() -> None:
    with pytest.raises(ValidationError):
        GoldEntityMention(
            sample_id="purchase_meeting",
            transcript_id="Purchase_meeting",
            segment_id="1",
            mention_text="акт сверки",
            normalized_name="Акт сверки",
            category="not_a_category",  # type: ignore[arg-type]
        )


def test_gold_jsonl_roundtrip(tmp_path: Path) -> None:
    mentions = [
        GoldEntityMention(
            sample_id="demo",
            transcript_id="demo",
            segment_id="0",
            mention_text="систему документооборота",
            normalized_name="Система документооборота",
            category="system",
            annotation_source="test",
        )
    ]
    path = tmp_path / "demo_mentions.jsonl"
    save_gold_mentions(path, mentions)
    loaded = load_gold_mentions(path)
    assert loaded == mentions


def test_gold_path_for_sample() -> None:
    assert gold_path_for_sample("purchase_meeting") == Path(
        "datasets/ner_gold/purchase_meeting_mentions.jsonl"
    )


def test_validate_gold_mentions_passes_when_mention_in_segment() -> None:
    transcript = _minimal_transcript()
    mentions = [
        GoldEntityMention(
            sample_id="demo",
            transcript_id="demo",
            segment_id="1",
            mention_text="акт сверки",
            normalized_name="Акт сверки",
            category="document",
            start_time=5.0,
            end_time=10.0,
        )
    ]
    report = validate_gold_mentions(mentions, transcript=transcript)
    assert report.valid is True
    assert report.issues == []


def test_validate_gold_mentions_reports_missing_mention_text() -> None:
    transcript = _minimal_transcript()
    mentions = [
        GoldEntityMention(
            sample_id="demo",
            transcript_id="demo",
            segment_id="1",
            mention_text="несуществующая сущность",
            normalized_name="Несуществующая сущность",
            category="document",
        )
    ]
    report = validate_gold_mentions(mentions, transcript=transcript)
    assert report.valid is False
    assert any(issue.issue_type == "mention_not_in_segment" for issue in report.issues)


def test_validate_gold_mentions_warns_on_duplicate() -> None:
    transcript = _minimal_transcript()
    base = dict(
        sample_id="demo",
        transcript_id="demo",
        segment_id="1",
        mention_text="акт сверки",
        normalized_name="Акт сверки",
        category="document",
    )
    mentions = [
        GoldEntityMention(**base),
        GoldEntityMention(**base),
    ]
    report = validate_gold_mentions(mentions, transcript=transcript)
    assert report.valid is True
    assert any(issue.issue_type == "duplicate_mention_warning" for issue in report.issues)


def test_validate_turn_based_gold_mention_passes() -> None:
    transcript = _minimal_transcript()
    turns = build_speaker_turns(transcript, sample_id="demo")
    turn = turns[1]
    mentions = [
        GoldEntityMention(
            sample_id="demo",
            transcript_id="demo",
            turn_id=turn.turn_id,
            segment_ids=["1"],
            speaker_label="Speaker_2",
            start_time=5.0,
            end_time=10.0,
            mention_text="акт сверки",
            normalized_name="Акт сверки",
            category="document",
        )
    ]
    report = validate_gold_mentions(mentions, transcript=transcript)
    assert report.valid is True
    assert report.issues == []


def test_validate_turn_based_gold_mention_reports_missing_text() -> None:
    transcript = _minimal_transcript()
    turns = build_speaker_turns(transcript, sample_id="demo")
    turn = turns[1]
    mentions = [
        GoldEntityMention(
            sample_id="demo",
            transcript_id="demo",
            turn_id=turn.turn_id,
            segment_ids=["1"],
            mention_text="несуществующая сущность",
            normalized_name="Несуществующая сущность",
            category="document",
        )
    ]
    report = validate_gold_mentions(mentions, transcript=transcript)
    assert report.valid is False
    assert any(issue.issue_type == "mention_not_in_turn" for issue in report.issues)


def test_validate_turn_based_gold_mention_reports_unknown_turn() -> None:
    transcript = _minimal_transcript()
    mentions = [
        GoldEntityMention(
            sample_id="demo",
            transcript_id="demo",
            turn_id="turn_demo_9999",
            segment_ids=["1"],
            mention_text="акт сверки",
            normalized_name="Акт сверки",
            category="document",
        )
    ]
    report = validate_gold_mentions(mentions, transcript=transcript)
    assert report.valid is False
    assert any(issue.issue_type == "unknown_turn" for issue in report.issues)
