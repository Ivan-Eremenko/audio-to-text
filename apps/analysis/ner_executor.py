"""DB-to-writer live NER executor for imported meetings.

Builds TurnChunk / WindowedTurnChunk / HistoryTurnChunk from Django rows, calls
the existing NER writer through an injectable provider, converts candidates into
prediction dict rows, and persists through ``run_ner_predictions_for_meeting``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from django.db.models import Prefetch

from apps.analysis.ner_runner import NerRunResult, run_ner_predictions_for_meeting
from apps.diarization.models import SpeakerTurn, SpeakerTurnSegment, TranscriptSegment
from apps.meetings.models import Meeting
from src.contracts.entities import ChunkExtractionResult, EntityMentionCandidate
from src.llm.experiments_config import DEFAULT_CONFIG_PATH, ExperimentSpec, load_experiment
from src.llm.providers.base import CompletionResult, LLMProvider
from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider
from src.ner.chunking import (
    HISTORY_FULL_THRESHOLD,
    HISTORY_RECENT_FULL,
    HistoryTurnChunk,
    TurnChunk,
    TurnSegmentPayload,
    WindowedTurnChunk,
    split_history_turns,
)
from src.ner.history_summarizer import summarize_turns
from src.ner.writer import (
    extract_chunk,
    extract_chunk_with_history,
    extract_chunk_windowed,
    writer_metadata,
)

ContextMode = Literal["window", "history"]


class LiveNerExecutorError(Exception):
    """Domain error while preparing or executing live NER for a meeting."""


@dataclass(frozen=True)
class LiveNerExecutorMetadata:
    """Counters and config identity for NerRunJob / audit hooks."""

    chunks_total: int
    chunks_processed: int
    experiment_id: str
    prompt_version: str
    model_id: str
    context_window: int
    limit_turns: int | None
    context_mode: ContextMode = "window"
    history_full_threshold: int = HISTORY_FULL_THRESHOLD
    history_recent_full: int = HISTORY_RECENT_FULL
    summary_used: bool = False
    failed_chunks: int = 0
    latency_sec: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class LiveNerExecutorResult:
    """Runner persistence result plus executor-only metadata."""

    run: NerRunResult
    metadata: LiveNerExecutorMetadata


def _meeting_sample_id(meeting: Meeting) -> str:
    sample_id = (meeting.sample_id or "").strip()
    return sample_id or str(meeting.id)


def _ordered_speaker_turns(meeting: Meeting):
    turn_segments_qs = (
        SpeakerTurnSegment.objects.select_related("transcript_segment")
        .order_by("position")
    )
    return (
        SpeakerTurn.objects.filter(meeting=meeting)
        .select_related("meeting_speaker")
        .prefetch_related(
            Prefetch("speakerturnsegment_set", queryset=turn_segments_qs)
        )
        .order_by("start_s", "source_turn_id")
    )


def _turn_to_chunk(turn: SpeakerTurn, *, sample_id: str) -> TurnChunk | None:
    text = (turn.text or "").strip()
    if not text:
        return None

    speaker_label = None
    if turn.meeting_speaker is not None:
        label = (turn.meeting_speaker.local_label or "").strip()
        speaker_label = label or None

    segments: list[TurnSegmentPayload] = []
    for link in turn.speakerturnsegment_set.all():
        segment: TranscriptSegment = link.transcript_segment
        segments.append(
            TurnSegmentPayload(
                segment_id=segment.source_segment_id,
                speaker_label=speaker_label,
                start_time=segment.start_s,
                end_time=segment.end_s,
                text=segment.text or "",
            )
        )

    return TurnChunk(
        sample_id=sample_id,
        turn_id=turn.source_turn_id,
        turn_text=turn.text,
        speaker_label=speaker_label,
        start_time=turn.start_s,
        end_time=turn.end_s,
        segments=segments,
    )


def build_db_turn_chunks(
    meeting: Meeting,
    *,
    limit_turns: int | None = None,
) -> list[TurnChunk]:
    """
    Build writer TurnChunk list from persisted SpeakerTurn rows.

    Turns are ordered by ``start_s``, then ``source_turn_id``. Empty / blank
    turns are skipped. ``limit_turns`` caps the number of resulting chunks.
    """
    sample_id = _meeting_sample_id(meeting)
    chunks: list[TurnChunk] = []
    for turn in _ordered_speaker_turns(meeting):
        chunk = _turn_to_chunk(turn, sample_id=sample_id)
        if chunk is None:
            continue
        chunks.append(chunk)
        if limit_turns is not None and len(chunks) >= limit_turns:
            break
    return chunks


def build_db_windowed_turn_chunks(
    meeting: Meeting,
    *,
    window_size: int,
    limit_turns: int | None = None,
    max_context_tokens: int = 1500,
) -> list[WindowedTurnChunk]:
    """
    Build windowed chunks from DB turns.

    All usable turns are loaded for context; ``limit_turns`` only limits which
    turns become extraction targets (first N after deterministic ordering).
    """
    if window_size < 0:
        raise LiveNerExecutorError("context_window / window_size must be >= 0.")

    all_chunks = build_db_turn_chunks(meeting, limit_turns=None)
    if not all_chunks:
        return []

    targets = all_chunks if limit_turns is None else all_chunks[:limit_turns]
    target_ids = {chunk.turn_id for chunk in targets}
    windowed: list[WindowedTurnChunk] = []

    for index, chunk in enumerate(all_chunks):
        if chunk.turn_id not in target_ids:
            continue
        start = max(0, index - window_size)
        end = min(len(all_chunks), index + window_size + 1)
        windowed.append(
            WindowedTurnChunk(
                target_turn=chunk,
                preceding_turns=all_chunks[start:index],
                following_turns=all_chunks[index + 1 : end],
                window_size=window_size,
                max_context_tokens=max_context_tokens,
            )
        )
    return windowed


def build_db_history_turn_chunks(
    meeting: Meeting,
    *,
    limit_turns: int | None = None,
    history_full_threshold: int = HISTORY_FULL_THRESHOLD,
    history_recent_full: int = HISTORY_RECENT_FULL,
) -> list[HistoryTurnChunk]:
    """
    Build history-aware chunks from DB turns with rolling fold points.

    All usable turns are loaded for preceding history; ``limit_turns`` only
    limits which turns become extraction targets.
    """
    try:
        split_history_turns(
            [],
            history_full_threshold=history_full_threshold,
            history_recent_full=history_recent_full,
        )
    except ValueError as exc:
        raise LiveNerExecutorError(str(exc)) from exc

    all_chunks = build_db_turn_chunks(meeting, limit_turns=None)
    if not all_chunks:
        return []

    targets = all_chunks if limit_turns is None else all_chunks[:limit_turns]
    target_ids = {chunk.turn_id for chunk in targets}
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

        if chunk.turn_id not in target_ids:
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


def prediction_rows_from_chunk_result(
    *,
    experiment_id: str,
    sample_id: str,
    model_id: str,
    turn_id: str,
    chunk_id: str,
    chunk_result: ChunkExtractionResult,
) -> list[dict[str, Any]]:
    """Convert writer candidates into ner_runner prediction dict rows."""
    rows: list[dict[str, Any]] = []
    for candidate in chunk_result.entities:
        payload = (
            candidate.model_dump()
            if isinstance(candidate, EntityMentionCandidate)
            else dict(candidate)
        )
        rows.append(
            {
                "experiment_id": experiment_id,
                "sample_id": sample_id,
                "model_id": model_id,
                "turn_id": turn_id,
                "chunk_id": chunk_id,
                **payload,
            }
        )
    return rows


def _accumulate_completion_stats(
    completions: list[CompletionResult],
    *,
    latency_sec: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    total_tokens: int | None,
) -> tuple[float, int | None, int | None, int | None]:
    for completion in completions:
        latency_sec += float(completion.latency_sec or 0.0)
        if completion.prompt_tokens is not None:
            prompt_tokens = (prompt_tokens or 0) + int(completion.prompt_tokens)
        if completion.completion_tokens is not None:
            completion_tokens = (completion_tokens or 0) + int(
                completion.completion_tokens
            )
        if completion.total_tokens is not None:
            total_tokens = (total_tokens or 0) + int(completion.total_tokens)
    return latency_sec, prompt_tokens, completion_tokens, total_tokens


def _load_experiment_or_raise(
    experiment_id: str,
    config_path: Path | str,
) -> ExperimentSpec:
    try:
        return load_experiment(experiment_id, config_path)
    except KeyError as exc:
        raise LiveNerExecutorError(str(exc)) from exc
    except FileNotFoundError as exc:
        raise LiveNerExecutorError(
            f"NER experiment config not found: {config_path}"
        ) from exc
    except Exception as exc:  # noqa: BLE001 - surface config load failures safely
        raise LiveNerExecutorError(
            f"Failed to load NER experiment {experiment_id!r}: {exc}"
        ) from exc


def _prepare_history_unit(
    unit: HistoryTurnChunk,
    *,
    provider: LLMProvider,
    experiment: ExperimentSpec,
    rolling_summary: str | None,
) -> tuple[HistoryTurnChunk, list[CompletionResult], str | None]:
    """
    Apply rolling history summary before NER extraction.

    On fold steps, updates summary from ``previous_summary + new turns``.
    Between folds, reuses the cached rolling summary without an LLM call.
    """
    if unit.needs_summary:
        summary_text, completions = summarize_turns(
            unit.turns_to_summarize,
            provider=provider,
            experiment=experiment,
            previous_summary=rolling_summary,
        )
        return unit.with_summary(summary_text), completions, summary_text
    if rolling_summary:
        return unit.with_summary(rolling_summary), [], rolling_summary
    return unit, [], rolling_summary


def run_live_ner_for_meeting(
    meeting: Meeting,
    *,
    experiment_id: str,
    pipeline_version: str,
    review_threshold: float = 0.7,
    context_window: int = 1,
    context_mode: ContextMode = "history",
    history_full_threshold: int = HISTORY_FULL_THRESHOLD,
    history_recent_full: int = HISTORY_RECENT_FULL,
    limit_turns: int | None = None,
    model_id: str | None = None,
    provider: LLMProvider | None = None,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    source: str = "live_ner",
    allow_running: bool = False,
) -> LiveNerExecutorResult:
    """
    Execute live NER for one meeting and persist via the shared runner boundary.

    Does not create or update ``NerRunJob``; callers own job lifecycle.
    ``experiment_id`` is the internal NER configuration handle (ADR-007).
    ``model_id`` optionally overrides the experiment's LM Studio model id.
    ``allow_running`` is forwarded when the job runner already marked the
    meeting analysis state as running before the LLM extraction.
    """
    if context_mode not in {"window", "history"}:
        raise LiveNerExecutorError("context_mode must be 'window' or 'history'.")
    if context_window < 0:
        raise LiveNerExecutorError("context_window must be >= 0.")
    if limit_turns is not None and limit_turns < 1:
        raise LiveNerExecutorError("limit_turns must be >= 1 when provided.")

    experiment = _load_experiment_or_raise(experiment_id, config_path)
    override = (model_id or "").strip()
    if override:
        experiment = replace(experiment, model_id=override)
    meta = writer_metadata(experiment)
    llm = provider or OpenAICompatibleProvider()

    units: list[TurnChunk | WindowedTurnChunk | HistoryTurnChunk]
    if context_mode == "history":
        units = list(
            build_db_history_turn_chunks(
                meeting,
                limit_turns=limit_turns,
                history_full_threshold=history_full_threshold,
                history_recent_full=history_recent_full,
            )
        )
    elif context_window > 0:
        units = list(
            build_db_windowed_turn_chunks(
                meeting,
                window_size=context_window,
                limit_turns=limit_turns,
            )
        )
    else:
        units = list(build_db_turn_chunks(meeting, limit_turns=limit_turns))

    if not units:
        raise LiveNerExecutorError(
            "No usable speaker turns found for this meeting. "
            "Import a transcript with turns before running live NER."
        )

    sample_id = _meeting_sample_id(meeting)
    predictions: list[dict[str, Any]] = []
    chunks_processed = 0
    failed_chunks = 0
    summary_used = False
    rolling_summary: str | None = None
    latency_sec = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    for unit in units:
        try:
            if isinstance(unit, HistoryTurnChunk):
                prepared, summary_completions, rolling_summary = _prepare_history_unit(
                    unit,
                    provider=llm,
                    experiment=experiment,
                    rolling_summary=rolling_summary,
                )
                if summary_completions:
                    summary_used = True
                    latency_sec, prompt_tokens, completion_tokens, total_tokens = (
                        _accumulate_completion_stats(
                            summary_completions,
                            latency_sec=latency_sec,
                            prompt_tokens=prompt_tokens,
                            completion_tokens=completion_tokens,
                            total_tokens=total_tokens,
                        )
                    )
                chunk_result, completions = extract_chunk_with_history(
                    prepared,
                    provider=llm,
                    experiment=experiment,
                )
                turn_id = prepared.target_turn.turn_id
            elif isinstance(unit, WindowedTurnChunk):
                chunk_result, completions = extract_chunk_windowed(
                    unit,
                    provider=llm,
                    experiment=experiment,
                )
                turn_id = unit.target_turn.turn_id
            else:
                chunk_result, completions = extract_chunk(
                    unit,
                    provider=llm,
                    experiment=experiment,
                )
                turn_id = unit.turn_id
        except LiveNerExecutorError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail-fast for writer/provider errors
            failed_chunks += 1
            if isinstance(unit, (WindowedTurnChunk, HistoryTurnChunk)):
                failed_turn_id = unit.target_turn.turn_id
            else:
                failed_turn_id = unit.turn_id
            raise LiveNerExecutorError(
                f"Live NER writer failed on turn {failed_turn_id}: {exc}"
            ) from exc

        chunks_processed += 1
        latency_sec, prompt_tokens, completion_tokens, total_tokens = (
            _accumulate_completion_stats(
                completions,
                latency_sec=latency_sec,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
        )
        predictions.extend(
            prediction_rows_from_chunk_result(
                experiment_id=experiment.experiment_id,
                sample_id=sample_id,
                model_id=experiment.model_id,
                turn_id=turn_id,
                chunk_id=chunk_result.chunk_id or turn_id,
                chunk_result=chunk_result,
            )
        )

    if not predictions:
        raise LiveNerExecutorError(
            "Live NER completed without extracting any entity mentions."
        )

    run_result = run_ner_predictions_for_meeting(
        meeting,
        predictions,
        pipeline_version=pipeline_version,
        review_threshold=review_threshold,
        source=source,
        allow_running=allow_running,
    )
    metadata = LiveNerExecutorMetadata(
        chunks_total=len(units),
        chunks_processed=chunks_processed,
        experiment_id=experiment.experiment_id,
        prompt_version=meta["prompt_version"],
        model_id=experiment.model_id,
        context_window=context_window,
        limit_turns=limit_turns,
        context_mode=context_mode,
        history_full_threshold=history_full_threshold,
        history_recent_full=history_recent_full,
        summary_used=summary_used,
        failed_chunks=failed_chunks,
        latency_sec=latency_sec,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    return LiveNerExecutorResult(run=run_result, metadata=metadata)
