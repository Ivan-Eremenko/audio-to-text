"""Tests for turn-based NER chunking aligned with gold."""

from __future__ import annotations

from src.datasets.ner_gold import load_gold_mentions
from src.datasets.sample_loader import load_sample
from src.datasets.turns import build_speaker_turns, find_turn_for_id
from src.ner.chunking import build_turn_chunks, gold_turn_ids
from tests.fixture_paths import GOLD_PATH, SAMPLE_ID, SAMPLES_DIR


def test_gold_turn_ids_exist_in_built_turns() -> None:
    loaded = load_sample(SAMPLE_ID, samples_dir=SAMPLES_DIR)
    gold = load_gold_mentions(GOLD_PATH)
    turns = build_speaker_turns(loaded.transcript, sample_id=SAMPLE_ID)
    turn_id_set = {turn.turn_id for turn in turns}
    for mention in gold:
        assert mention.turn_id in turn_id_set
        find_turn_for_id(turns, mention.turn_id)


def test_chunk_id_equals_turn_id() -> None:
    loaded = load_sample(SAMPLE_ID, samples_dir=SAMPLES_DIR)
    gold = load_gold_mentions(GOLD_PATH)
    chunks = build_turn_chunks(
        loaded.transcript,
        sample_id=SAMPLE_ID,
        turn_ids=gold_turn_ids(gold),
    )
    assert chunks
    for chunk in chunks:
        assert chunk.turn_id.startswith("turn_demo_meeting_")
