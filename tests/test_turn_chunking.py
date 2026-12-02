"""Tests for turn-based NER chunking aligned with gold."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.datasets.ner_gold import gold_path_for_sample, load_gold_mentions
from src.datasets.sample_loader import load_sample
from src.datasets.turns import build_speaker_turns, find_turn_for_id
from src.ner.chunking import build_turn_chunks, gold_turn_ids


SAMPLES_DIR = Path("datasets/samples")


@pytest.mark.skipif(
    not Path("datasets/ner_gold/purchase_meeting_mentions.jsonl").exists(),
    reason="gold file missing",
)
def test_gold_turn_ids_exist_in_built_turns() -> None:
    loaded = load_sample("purchase_meeting", samples_dir=SAMPLES_DIR)
    gold = load_gold_mentions(gold_path_for_sample("purchase_meeting"))
    turns = build_speaker_turns(loaded.transcript, sample_id="purchase_meeting")
    turn_id_set = {turn.turn_id for turn in turns}
    for mention in gold:
        assert mention.turn_id in turn_id_set
        find_turn_for_id(turns, mention.turn_id)


@pytest.mark.skipif(
    not Path("datasets/ner_gold/purchase_meeting_mentions.jsonl").exists(),
    reason="gold file missing",
)
def test_chunk_id_equals_turn_id() -> None:
    loaded = load_sample("purchase_meeting", samples_dir=SAMPLES_DIR)
    gold = load_gold_mentions(gold_path_for_sample("purchase_meeting"))
    chunks = build_turn_chunks(
        loaded.transcript,
        sample_id="purchase_meeting",
        turn_ids=gold_turn_ids(gold),
    )
    assert chunks
    for chunk in chunks:
        assert chunk.turn_id.startswith("turn_purchase_meeting_")
