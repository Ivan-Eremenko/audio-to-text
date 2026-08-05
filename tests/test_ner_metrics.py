"""Tests for gold matching metrics (multi-label + nested spans)."""

from __future__ import annotations

import pytest

pytest.importorskip("rapidfuzz")
pytest.importorskip("yaml")
pytestmark = pytest.mark.ml

from src.contracts.entities import GoldEntityMention
from src.ner.metrics import (
    GoldMentionKey,
    PredMention,
    gold_to_keys,
    match_mentions,
    normalize_mention_text,
)


def test_normalize_mention_text_collapses_whitespace() -> None:
    assert normalize_mention_text("  объем   закупок ") == "объем закупок"


def test_multi_label_same_span_different_categories() -> None:
    """``объем закупок`` as business_process and metric — two TP with two preds."""
    gold = [
        GoldMentionKey("turn_0069", "объем закупок", "business_process", "Закупки", "объем закупок"),
        GoldMentionKey("turn_0069", "объем закупок", "metric", "Объем закупок", "объем закупок"),
    ]
    preds = [
        PredMention("turn_0069", "объем закупок", "объем закупок", "business_process", "1", "Закупки"),
        PredMention("turn_0069", "объем закупок", "объем закупок", "metric", "1", "Объем закупок"),
    ]
    assignment = match_mentions(gold, preds)
    assert len(assignment.matched_pairs) == 2
    assert not assignment.unmatched_gold
    assert not assignment.unmatched_preds


def test_nested_spans_longest_match_one_tp() -> None:
    """Short pred must match longer gold only (one TP), not both metric rows."""
    gold = [
        GoldMentionKey("turn_0108", "объем закупок", "metric", "A", "объем закупок"),
        GoldMentionKey("turn_0108", "объем закупок рублей", "metric", "B", "объем закупок рублей"),
    ]
    preds = [
        PredMention("turn_0108", "объем закупок", "объем закупок", "metric", "1", "A"),
    ]
    assignment = match_mentions(gold, preds)
    assert len(assignment.matched_pairs) == 1
    _, matched_gold = assignment.matched_pairs[0]
    assert matched_gold.mention_text_norm == "объем закупок рублей"
    assert len(assignment.unmatched_gold) == 1
    assert assignment.unmatched_gold[0].mention_text_norm == "объем закупок"


def test_gold_to_keys_ignores_missing_turn_id() -> None:
    mentions = [
        GoldEntityMention(
            sample_id="s",
            transcript_id="T",
            turn_id=None,
            mention_text="x",
            normalized_name="X",
            category="system",
        )
    ]
    assert gold_to_keys(mentions) == []
