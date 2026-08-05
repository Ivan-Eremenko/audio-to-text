"""Tests for LLM draft adjudication helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.datasets.adjudicate import adjudicate_drafts, draft_to_gold, load_jsonl
from tests.fixture_paths import SAMPLE_ID, SAMPLES_DIR


def test_draft_to_gold_maps_prediction_record() -> None:
    draft = {
        "sample_id": "demo_meeting",
        "turn_id": "turn_demo_meeting_0006",
        "chunk_id": "turn_demo_meeting_0006",
        "segment_id": "15",
        "speaker_label": "Speaker_2",
        "start_time": 176.12,
        "end_time": 219.54,
        "mention_text": "борду транспорт",
        "normalized_name": "Дашборд по транспорту",
        "category": "document",
    }

    gold = draft_to_gold(draft, transcript_id="Demo_meeting")

    assert gold.turn_id == "turn_demo_meeting_0006"
    assert gold.segment_ids == ["15"]
    assert gold.mention_text == "борду транспорт"
    assert gold.annotation_source == "llm_draft_adjudicated_v1"


def test_adjudicate_auto_accept_writes_gold_and_progress(tmp_path: Path) -> None:
    draft_path = tmp_path / "draft.jsonl"
    draft = {
        "sample_id": "demo_meeting",
        "turn_id": "turn_demo_meeting_0006",
        "chunk_id": "turn_demo_meeting_0006",
        "segment_id": "15",
        "speaker_label": "Speaker_2",
        "start_time": 176.12,
        "end_time": 219.54,
        "mention_text": "борду транспорт",
        "normalized_name": "Дашборд по транспорту",
        "category": "document",
    }
    draft_path.write_text(json.dumps(draft, ensure_ascii=False) + "\n", encoding="utf-8")
    output_path = tmp_path / "demo_meeting_mentions.adjudicated.jsonl"
    v0_gold_dir = tmp_path / "v0"
    v0_gold_dir.mkdir()

    counts = adjudicate_drafts(
        draft_path=draft_path,
        output_path=output_path,
        sample_id=SAMPLE_ID,
        samples_dir=SAMPLES_DIR,
        v0_gold_dir=v0_gold_dir,
        auto_accept=True,
    )

    assert counts == {"accepted": 1, "rejected": 0, "uncertain": 0, "skipped": 0}
    rows = load_jsonl(output_path)
    assert rows[0]["normalized_name"] == "Дашборд по транспорту"
    assert (tmp_path / "demo_meeting_mentions.adjudicated.jsonl.progress.json").exists()


def test_adjudicate_requires_resume_for_existing_output(tmp_path: Path) -> None:
    draft_path = tmp_path / "draft.jsonl"
    draft_path.write_text("", encoding="utf-8")
    output_path = tmp_path / "existing.jsonl"
    output_path.write_text("", encoding="utf-8")
    v0_gold_dir = tmp_path / "v0"
    v0_gold_dir.mkdir()

    with pytest.raises(FileExistsError):
        adjudicate_drafts(
            draft_path=draft_path,
            output_path=output_path,
            sample_id=SAMPLE_ID,
            samples_dir=SAMPLES_DIR,
            v0_gold_dir=v0_gold_dir,
            auto_accept=True,
        )
