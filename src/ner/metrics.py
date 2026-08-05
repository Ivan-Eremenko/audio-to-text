"""Gold evaluation metrics for NER benchmark (multi-label + nested spans)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel
from rapidfuzz import fuzz

from src.contracts.entities import ChunkExtractionResult, EntityCategory, GoldEntityMention, ValidationReport

FUZZY_THRESHOLD = 85
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_mention_text(text: str) -> str:
    """Normalize mention text for comparison only."""
    return _WHITESPACE_RE.sub(" ", text.strip()).casefold()


@dataclass(frozen=True)
class PredMention:
    turn_id: str
    mention_text: str
    mention_text_norm: str
    category: EntityCategory
    segment_id: str
    normalized_name: str


@dataclass(frozen=True)
class GoldMentionKey:
    turn_id: str
    mention_text_norm: str
    category: EntityCategory
    normalized_name: str
    mention_text: str


def gold_to_keys(mentions: list[GoldEntityMention]) -> list[GoldMentionKey]:
    keys: list[GoldMentionKey] = []
    for mention in mentions:
        if not mention.turn_id:
            continue
        keys.append(
            GoldMentionKey(
                turn_id=mention.turn_id,
                mention_text_norm=normalize_mention_text(mention.mention_text),
                category=mention.category,
                normalized_name=mention.normalized_name,
                mention_text=mention.mention_text,
            )
        )
    return keys


def preds_from_chunks(chunks: list[ChunkExtractionResult]) -> list[PredMention]:
    preds: list[PredMention] = []
    for chunk in chunks:
        turn_id = chunk.chunk_id
        for entity in chunk.entities:
            preds.append(
                PredMention(
                    turn_id=turn_id,
                    mention_text=entity.mention_text,
                    mention_text_norm=normalize_mention_text(entity.mention_text),
                    category=entity.category,
                    segment_id=entity.segment_id,
                    normalized_name=entity.normalized_name,
                )
            )
    return preds


def spans_overlap(pred_norm: str, gold_norm: str) -> bool:
    if pred_norm == gold_norm:
        return True
    if pred_norm in gold_norm or gold_norm in pred_norm:
        return True
    return fuzz.ratio(pred_norm, gold_norm) >= FUZZY_THRESHOLD


@dataclass
class MatchAssignment:
    matched_pairs: list[tuple[PredMention, GoldMentionKey]] = field(default_factory=list)
    unmatched_gold: list[GoldMentionKey] = field(default_factory=list)
    unmatched_preds: list[PredMention] = field(default_factory=list)
    wrong_category_pairs: list[tuple[PredMention, GoldMentionKey]] = field(default_factory=list)


def match_mentions(
    gold_keys: list[GoldMentionKey],
    preds: list[PredMention],
) -> MatchAssignment:
    """
    Greedy longest-match assignment per turn.

    One pred matches at most one gold row; one gold row at most one pred.
    Category must match for TP; span overlap with longest gold preferred.
    """
    assignment = MatchAssignment()
    gold_by_turn: dict[str, list[GoldMentionKey]] = {}
    pred_by_turn: dict[str, list[PredMention]] = {}

    for gold in gold_keys:
        gold_by_turn.setdefault(gold.turn_id, []).append(gold)
    for pred in preds:
        pred_by_turn.setdefault(pred.turn_id, []).append(pred)

    matched_gold_ids: set[tuple[str, str, str]] = set()
    matched_pred_ids: set[tuple[str, str, str]] = set()

    for turn_id, turn_preds in pred_by_turn.items():
        turn_gold = gold_by_turn.get(turn_id, [])
        sorted_preds = sorted(turn_preds, key=lambda item: len(item.mention_text_norm), reverse=True)

        for pred in sorted_preds:
            pred_key = (pred.turn_id, pred.mention_text_norm, pred.category)
            if pred_key in matched_pred_ids:
                continue

            candidates: list[GoldMentionKey] = []
            wrong_category: list[GoldMentionKey] = []
            for gold in turn_gold:
                gold_key = (gold.turn_id, gold.mention_text_norm, gold.category)
                if gold_key in matched_gold_ids:
                    continue
                if not spans_overlap(pred.mention_text_norm, gold.mention_text_norm):
                    continue
                if pred.category == gold.category:
                    candidates.append(gold)
                else:
                    wrong_category.append(gold)

            if not candidates:
                if wrong_category:
                    assignment.wrong_category_pairs.append((pred, wrong_category[0]))
                assignment.unmatched_preds.append(pred)
                matched_pred_ids.add(pred_key)
                continue

            best = max(candidates, key=lambda gold: len(gold.mention_text_norm))
            best_key = (best.turn_id, best.mention_text_norm, best.category)
            assignment.matched_pairs.append((pred, best))
            matched_gold_ids.add(best_key)
            matched_pred_ids.add(pred_key)

    for gold in gold_keys:
        gold_key = (gold.turn_id, gold.mention_text_norm, gold.category)
        if gold_key not in matched_gold_ids:
            assignment.unmatched_gold.append(gold)

    return assignment


class BenchmarkMetrics(BaseModel):
    schema_validity_rate: float
    span_validity_rate: float
    mention_recall: float
    mention_precision: float
    category_accuracy: float
    normalization_match_rate: float
    gold_count: int
    pred_count: int
    matched_count: int
    chunk_count: int
    failed_chunk_count: int
    missed_count: int
    hallucinated_count: int
    wrong_category_count: int
    entity_recall: float = 0.0
    noise_ratio: float = 0.0
    canonical_entity_count: int = 0
    canonical_noise_ratio: float = 0.0


def compute_schema_validity_rate(*, total_chunks: int, valid_chunks: int) -> float:
    if total_chunks == 0:
        return 0.0
    return valid_chunks / total_chunks


def compute_span_validity_rate(
    chunks: list[ChunkExtractionResult],
    validations: list[ValidationReport],
) -> float:
    total_candidates = 0
    valid_candidates = 0
    invalid_types = {"mention_not_in_segment", "unknown_segment", "empty_mention", "time_bounds", "invalid_confidence"}

    for chunk, validation in zip(chunks, validations):
        invalid_indices = {
            issue.candidate_index
            for issue in validation.issues
            if issue.issue_type in invalid_types and issue.candidate_index is not None
        }
        for index, _entity in enumerate(chunk.entities):
            total_candidates += 1
            if index not in invalid_indices:
                valid_candidates += 1

    if total_candidates == 0:
        return 0.0
    return valid_candidates / total_candidates


def compute_benchmark_metrics(
    *,
    gold_keys: list[GoldMentionKey],
    preds: list[PredMention],
    chunks: list[ChunkExtractionResult],
    validations: list[ValidationReport],
    schema_valid_chunks: int,
    failed_chunk_count: int,
    entity_recall: float = 0.0,
    canonical_entity_count: int = 0,
    canonical_noise_ratio: float = 0.0,
) -> BenchmarkMetrics:
    assignment = match_mentions(gold_keys, preds)
    matched = assignment.matched_pairs
    recall = len(matched) / len(gold_keys) if gold_keys else 0.0
    precision = len(matched) / len(preds) if preds else 0.0
    
    noise_ratio = len(assignment.unmatched_preds) / len(preds) if preds else 0.0

    category_correct = 0
    normalization_correct = 0
    for pred, gold in matched:
        category_correct += 1
        if fuzz.ratio(pred.normalized_name, gold.normalized_name) >= FUZZY_THRESHOLD:
            normalization_correct += 1

    category_accuracy = category_correct / len(matched) if matched else 0.0
    normalization_match_rate = normalization_correct / len(matched) if matched else 0.0

    return BenchmarkMetrics(
        schema_validity_rate=compute_schema_validity_rate(
            total_chunks=len(chunks) + failed_chunk_count,
            valid_chunks=schema_valid_chunks,
        ),
        span_validity_rate=compute_span_validity_rate(chunks, validations),
        mention_recall=recall,
        mention_precision=precision,
        category_accuracy=category_accuracy,
        normalization_match_rate=normalization_match_rate,
        gold_count=len(gold_keys),
        pred_count=len(preds),
        matched_count=len(matched),
        chunk_count=len(chunks),
        failed_chunk_count=failed_chunk_count,
        missed_count=len(assignment.unmatched_gold),
        hallucinated_count=len(assignment.unmatched_preds),
        wrong_category_count=len(assignment.wrong_category_pairs),
        entity_recall=entity_recall,
        noise_ratio=noise_ratio,
        canonical_entity_count=canonical_entity_count,
        canonical_noise_ratio=canonical_noise_ratio,
    )


def error_buckets(assignment: MatchAssignment) -> dict[str, list[str]]:
    return {
        "missed": [
            f"{gold.turn_id}: {gold.mention_text!r} ({gold.category})"
            for gold in assignment.unmatched_gold
        ],
        "hallucinated": [
            f"{pred.turn_id}: {pred.mention_text!r} ({pred.category})"
            for pred in assignment.unmatched_preds
        ],
        "wrong_category": [
            f"{pred.turn_id}: pred={pred.mention_text!r}/{pred.category} vs gold={gold.mention_text!r}/{gold.category}"
            for pred, gold in assignment.wrong_category_pairs
        ],
        "bad_normalization": [],
    }
