"""Turn-based chunks for NER writer (one chunk = one speaker turn with gold)."""

from __future__ import annotations

from dataclasses import dataclass

from src.contracts.entities import GoldEntityMention
from src.contracts.transcript import MeetingTranscript, TranscriptSegment
from src.datasets.turns import TurnBuildConfig, build_speaker_turns, find_turn_for_id


@dataclass(frozen=True)
class TurnSegmentPayload:
    segment_id: str
    speaker_label: str | None
    start_time: float
    end_time: float
    text: str


@dataclass(frozen=True)
class TurnChunk:
    """
    Writer input unit aligned with gold ``turn_id``.

    ``ChunkExtractionResult.chunk_id`` must equal ``turn_id``.
    """

    sample_id: str
    turn_id: str
    turn_text: str
    speaker_label: str | None
    start_time: float
    end_time: float
    segments: list[TurnSegmentPayload]


HISTORY_FULL_THRESHOLD = 10
HISTORY_RECENT_FULL = 5


@dataclass(frozen=True)
class HistorySplit:
    """One rolling-history step for a target turn."""

    turns_to_summarize: list[TurnChunk]
    recent_history: list[TurnChunk]
    folded_count: int


def split_history_turns(
    preceding: list[TurnChunk],
    *,
    folded_count: int = 0,
    history_full_threshold: int = HISTORY_FULL_THRESHOLD,
    history_recent_full: int = HISTORY_RECENT_FULL,
) -> HistorySplit:
    """
    Rolling split of preceding turns relative to already-folded prefix.

    Unsummarized turns (``preceding[folded_count:]``) accumulate verbatim in
    ``recent_history``. When their count reaches ``history_full_threshold``,
    everything except the last ``history_recent_full`` is folded into a summary
    update (``turns_to_summarize``) and ``folded_count`` advances.

    In sequential processing the trigger hits exactly at the threshold; ``>=``
    also catches skipped targets by folding all but the recent tail in one step.
    """
    if history_full_threshold < 1:
        raise ValueError("history_full_threshold must be >= 1")
    if history_recent_full < 1:
        raise ValueError("history_recent_full must be >= 1")
    if history_recent_full >= history_full_threshold:
        raise ValueError("history_recent_full must be < history_full_threshold")
    if folded_count < 0:
        raise ValueError("folded_count must be >= 0")
    if folded_count > len(preceding):
        raise ValueError("folded_count cannot exceed len(preceding)")

    unsummarized = list(preceding[folded_count:])
    if len(unsummarized) < history_full_threshold:
        return HistorySplit(
            turns_to_summarize=[],
            recent_history=unsummarized,
            folded_count=folded_count,
        )

    turns_to_summarize = list(unsummarized[:-history_recent_full])
    recent_history = list(unsummarized[-history_recent_full:])
    return HistorySplit(
        turns_to_summarize=turns_to_summarize,
        recent_history=recent_history,
        folded_count=folded_count + len(turns_to_summarize),
    )


def _format_turn_line(prefix: str, turn: TurnChunk) -> str:
    speaker = turn.speaker_label or "Unknown"
    return f"[{prefix}] [{speaker}, {int(turn.start_time)}s]: {turn.turn_text}"


@dataclass(frozen=True)
class WindowedTurnChunk:
    """
    Writer input unit with context window.
    """

    target_turn: TurnChunk
    preceding_turns: list[TurnChunk]
    following_turns: list[TurnChunk]
    window_size: int = 2
    max_context_tokens: int = 1500

    def format_for_prompt(self) -> str:
        """Format context and target turns for LLM prompt."""
        # Simple token estimation (4 chars per token)
        # We start with the target turn
        target_line = _format_turn_line("TARGET", self.target_turn)
        
        # We add context turns until we reach the limit
        preceding_lines = []
        following_lines = []
        
        # We prioritize turns closer to the target
        p_idx = len(self.preceding_turns) - 1
        f_idx = 0
        
        current_tokens = len(target_line) // 4
        
        while (p_idx >= 0 or f_idx < len(self.following_turns)) and current_tokens < self.max_context_tokens:
            # Add one preceding
            if p_idx >= 0:
                turn = self.preceding_turns[p_idx]
                line = _format_turn_line("CONTEXT", turn)
                tokens = len(line) // 4
                if current_tokens + tokens <= self.max_context_tokens:
                    preceding_lines.insert(0, line)
                    current_tokens += tokens
                p_idx -= 1
            
            # Add one following
            if f_idx < len(self.following_turns) and current_tokens < self.max_context_tokens:
                turn = self.following_turns[f_idx]
                line = _format_turn_line("CONTEXT", turn)
                tokens = len(line) // 4
                if current_tokens + tokens <= self.max_context_tokens:
                    following_lines.append(line)
                    current_tokens += tokens
                f_idx += 1
                
        return "\n".join(preceding_lines + [target_line] + following_lines)


@dataclass(frozen=True)
class HistoryTurnChunk:
    """
    Writer input with preceding-turn history (optional LLM summary of older turns).
    """

    target_turn: TurnChunk
    recent_history: list[TurnChunk]
    turns_to_summarize: list[TurnChunk]
    summary_text: str | None = None
    history_full_threshold: int = HISTORY_FULL_THRESHOLD
    history_recent_full: int = HISTORY_RECENT_FULL

    @property
    def summarized_turn_ids(self) -> list[str]:
        return [turn.turn_id for turn in self.turns_to_summarize]

    @property
    def needs_summary(self) -> bool:
        return bool(self.turns_to_summarize)

    def with_summary(self, summary_text: str) -> HistoryTurnChunk:
        return HistoryTurnChunk(
            target_turn=self.target_turn,
            recent_history=self.recent_history,
            turns_to_summarize=self.turns_to_summarize,
            summary_text=summary_text,
            history_full_threshold=self.history_full_threshold,
            history_recent_full=self.history_recent_full,
        )

    def format_for_prompt(self) -> str:
        """Format summarized history, recent history, and target for the NER prompt."""
        blocks: list[str] = []
        if self.summary_text and self.summary_text.strip():
            blocks.append("[HISTORY_SUMMARY]")
            blocks.append(self.summary_text.strip())
            blocks.append("")
        if self.recent_history:
            blocks.append("[HISTORY]")
            for turn in self.recent_history:
                speaker = turn.speaker_label or "Unknown"
                blocks.append(f"[{speaker}, {int(turn.start_time)}s]: {turn.turn_text}")
            blocks.append("")
        blocks.append(_format_turn_line("TARGET", self.target_turn))
        return "\n".join(blocks)


def build_turn_chunks(
    transcript: MeetingTranscript,
    *,
    sample_id: str,
    turn_ids: set[str] | None = None,
    config: TurnBuildConfig | None = None,
) -> list[TurnChunk]:
    """Build turn chunks; optionally filter to specific ``turn_id`` values."""
    segments_by_id = {segment.segment_id: segment for segment in transcript.segments}
    turns = build_speaker_turns(transcript, sample_id=sample_id, config=config)
    chunks: list[TurnChunk] = []

    for turn in turns:
        if turn.turn_id is None:
            continue
        if turn_ids is not None and turn.turn_id not in turn_ids:
            continue
        if not turn.text or not turn.text.strip():
            continue

        segment_payloads: list[TurnSegmentPayload] = []
        for ref in turn.segments:
            segment = segments_by_id.get(ref.segment_id)
            if segment is None:
                continue
            segment_payloads.append(
                TurnSegmentPayload(
                    segment_id=segment.segment_id,
                    speaker_label=segment.speaker_label,
                    start_time=segment.start_time,
                    end_time=segment.end_time,
                    text=segment.text,
                )
            )

        chunks.append(
            TurnChunk(
                sample_id=sample_id,
                turn_id=turn.turn_id,
                turn_text=turn.text,
                speaker_label=turn.speaker_label,
                start_time=turn.start_time,
                end_time=turn.end_time,
                segments=segment_payloads,
            )
        )
    return chunks


def build_windowed_turn_chunks(
    transcript: MeetingTranscript,
    *,
    sample_id: str,
    target_turn_ids: set[str] | None = None,
    window_size: int = 2,
    max_context_tokens: int = 1500,
    config: TurnBuildConfig | None = None,
) -> list[WindowedTurnChunk]:
    """
    Build windowed turn chunks.
    
    First builds all turns in transcript order, then wraps only target turns.
    """
    # Build all chunks first to have full context
    all_chunks = build_turn_chunks(transcript, sample_id=sample_id, config=config)
    windowed_chunks: list[WindowedTurnChunk] = []

    for i, chunk in enumerate(all_chunks):
        if target_turn_ids is not None and chunk.turn_id not in target_turn_ids:
            continue

        start = max(0, i - window_size)
        end = min(len(all_chunks), i + window_size + 1)

        preceding = all_chunks[start:i]
        following = all_chunks[i + 1 : end]

        windowed_chunks.append(
            WindowedTurnChunk(
                target_turn=chunk,
                preceding_turns=preceding,
                following_turns=following,
                window_size=window_size,
                max_context_tokens=max_context_tokens,
            )
        )
    return windowed_chunks


def build_history_turn_chunks(
    transcript: MeetingTranscript,
    *,
    sample_id: str,
    target_turn_ids: set[str] | None = None,
    history_full_threshold: int = HISTORY_FULL_THRESHOLD,
    history_recent_full: int = HISTORY_RECENT_FULL,
    config: TurnBuildConfig | None = None,
) -> list[HistoryTurnChunk]:
    """
    Build history-aware turn chunks with rolling fold points.

    ``turns_to_summarize`` is non-empty only on fold steps (or the next emitted
    target if a fold landed on a filtered-out turn). Summary text is filled
    later by the caller, carrying the rolling summary across targets.
    """
    all_chunks = build_turn_chunks(transcript, sample_id=sample_id, config=config)
    history_chunks: list[HistoryTurnChunk] = []
    folded_count = 0
    pending_to_summarize: list[TurnChunk] = []

    for index, chunk in enumerate(all_chunks):
        preceding = all_chunks[:index]
        split = split_history_turns(
            preceding,
            folded_count=folded_count,
            history_full_threshold=history_full_threshold,
            history_recent_full=history_recent_full,
        )
        folded_count = split.folded_count
        if split.turns_to_summarize:
            pending_to_summarize.extend(split.turns_to_summarize)

        if target_turn_ids is not None and chunk.turn_id not in target_turn_ids:
            continue

        history_chunks.append(
            HistoryTurnChunk(
                target_turn=chunk,
                recent_history=split.recent_history,
                turns_to_summarize=list(pending_to_summarize),
                summary_text=None,
                history_full_threshold=history_full_threshold,
                history_recent_full=history_recent_full,
            )
        )
        pending_to_summarize = []
    return history_chunks


def gold_turn_ids(mentions: list[GoldEntityMention]) -> set[str]:
    """Collect non-empty turn ids from gold mentions."""
    return {mention.turn_id for mention in mentions if mention.turn_id}


def resolve_turn_chunk(
    transcript: MeetingTranscript,
    *,
    sample_id: str,
    turn_id: str,
    config: TurnBuildConfig | None = None,
) -> TurnChunk:
    """Build a single turn chunk by id."""
    turns = build_speaker_turns(transcript, sample_id=sample_id, config=config)
    turn = find_turn_for_id(turns, turn_id)
    chunks = build_turn_chunks(transcript, sample_id=sample_id, turn_ids={turn_id}, config=config)
    if not chunks:
        raise ValueError(f"No chunk built for turn_id {turn_id!r}")
    return chunks[0]


def segments_for_turn(transcript: MeetingTranscript, turn_id: str, *, sample_id: str) -> list[TranscriptSegment]:
    """Return transcript segments referenced by a turn."""
    turns = build_speaker_turns(transcript, sample_id=sample_id)
    turn = find_turn_for_id(turns, turn_id)
    by_id = {segment.segment_id: segment for segment in transcript.segments}
    return [by_id[ref.segment_id] for ref in turn.segments if ref.segment_id in by_id]
