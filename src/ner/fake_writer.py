"""Deterministic fake NER writer for plumbing validation."""

from __future__ import annotations

import re

from src.contracts.entities import (
    ChunkExtractionResult,
    EntityCategory,
    EntityMentionCandidate,
)
from src.contracts.transcript import TranscriptSegment

_CATEGORY_RULES: list[tuple[str, EntityCategory, str]] = [
    (r"систем", "system", "Система"),
    (r"акт|отч[её]т|документ", "document", "Документ"),
    (r"нужно|должен|требуется", "requirement", "Требование"),
]


def _first_meaningful_phrase(text: str, *, max_words: int = 4) -> str:
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    if not words:
        return text.strip()[:40] or "фрагмент"
    phrase = " ".join(words[:max_words])
    return phrase


def _pick_mention(segment: TranscriptSegment) -> tuple[str, EntityCategory, str]:
    """Return (mention_text, category, normalized_name)."""
    text_lower = segment.text.lower()
    for pattern, category, normalized in _CATEGORY_RULES:
        match = re.search(pattern, text_lower, flags=re.UNICODE)
        if match:
            start, end = match.span()
            mention = segment.text[start:end]
            if mention.strip():
                return mention, category, normalized

    phrase = _first_meaningful_phrase(segment.text)
    return phrase, "business_process", phrase[:1].upper() + phrase[1:]


def build_fake_chunk_result(
    *,
    chunk_id: str,
    segments: list[TranscriptSegment],
) -> ChunkExtractionResult:
    """Build a deterministic ``ChunkExtractionResult`` grounded in segment text."""
    entities: list[EntityMentionCandidate] = []
    for segment in segments:
        mention_text, category, normalized_name = _pick_mention(segment)
        entities.append(
            EntityMentionCandidate(
                segment_id=segment.segment_id,
                speaker_label=segment.speaker_label,
                start_time=segment.start_time,
                end_time=segment.end_time,
                mention_text=mention_text,
                normalized_name=normalized_name,
                category=category,
                confidence=0.75,
                extraction_evidence=f"Fake match in segment {segment.segment_id}",
                reasoning_summary=f"Deterministic rule for category {category}",
            )
        )

    return ChunkExtractionResult(
        chunk_id=chunk_id,
        transcript_segment_ids=[segment.segment_id for segment in segments],
        entities=entities,
    )
