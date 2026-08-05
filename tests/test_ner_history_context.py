"""Tests for preceding-history NER context chunking and prompt formatting."""

from __future__ import annotations

from src.ner.chunking import (
    HISTORY_FULL_THRESHOLD,
    HISTORY_RECENT_FULL,
    HistoryTurnChunk,
    TurnChunk,
    TurnSegmentPayload,
    split_history_turns,
)


def _turn(index: int, *, text: str | None = None) -> TurnChunk:
    turn_id = f"turn-{index:02d}"
    body = text if text is not None else f"Text for {turn_id}"
    return TurnChunk(
        sample_id="sample",
        turn_id=turn_id,
        turn_text=body,
        speaker_label=f"SPEAKER_{(index % 2) + 1:02d}",
        start_time=float(index * 10),
        end_time=float(index * 10 + 5),
        segments=[
            TurnSegmentPayload(
                segment_id=f"seg-{turn_id}",
                speaker_label=f"SPEAKER_{(index % 2) + 1:02d}",
                start_time=float(index * 10),
                end_time=float(index * 10 + 5),
                text=body,
            )
        ],
    )


def test_split_history_turns_below_threshold_keeps_all_verbatim() -> None:
    preceding = [_turn(i) for i in range(9)]
    split = split_history_turns(preceding)
    assert split.turns_to_summarize == []
    assert [turn.turn_id for turn in split.recent_history] == [
        f"turn-{i:02d}" for i in range(9)
    ]
    assert split.folded_count == 0


def test_split_history_turns_at_threshold_folds_older_half() -> None:
    preceding = [_turn(i) for i in range(10)]
    split = split_history_turns(preceding)
    assert [turn.turn_id for turn in split.turns_to_summarize] == [
        f"turn-{i:02d}" for i in range(5)
    ]
    assert [turn.turn_id for turn in split.recent_history] == [
        f"turn-{i:02d}" for i in range(5, 10)
    ]
    assert split.folded_count == 5


def test_split_history_turns_accumulates_after_fold_without_resummarizing() -> None:
    preceding = [_turn(i) for i in range(14)]
    split = split_history_turns(preceding, folded_count=5)
    assert split.turns_to_summarize == []
    assert [turn.turn_id for turn in split.recent_history] == [
        f"turn-{i:02d}" for i in range(5, 14)
    ]
    assert split.folded_count == 5


def test_split_history_turns_second_fold_at_next_threshold() -> None:
    preceding = [_turn(i) for i in range(15)]
    split = split_history_turns(preceding, folded_count=5)
    assert [turn.turn_id for turn in split.turns_to_summarize] == [
        f"turn-{i:02d}" for i in range(5, 10)
    ]
    assert [turn.turn_id for turn in split.recent_history] == [
        f"turn-{i:02d}" for i in range(10, 15)
    ]
    assert split.folded_count == 10


def test_split_history_turns_rolling_cycle_over_twenty() -> None:
    """Simulate sequential targets: folds only when unsummarized hits threshold."""
    all_turns = [_turn(i) for i in range(20)]
    folded_count = 0
    fold_points: list[tuple[int, list[str]]] = []
    for index in range(len(all_turns) + 1):
        preceding = all_turns[:index]
        split = split_history_turns(preceding, folded_count=folded_count)
        if split.turns_to_summarize:
            fold_points.append(
                (index, [turn.turn_id for turn in split.turns_to_summarize])
            )
        folded_count = split.folded_count

    assert fold_points == [
        (10, [f"turn-{i:02d}" for i in range(5)]),
        (15, [f"turn-{i:02d}" for i in range(5, 10)]),
        (20, [f"turn-{i:02d}" for i in range(10, 15)]),
    ]
    assert folded_count == 15


def test_history_turn_chunk_format_without_summary() -> None:
    chunk = HistoryTurnChunk(
        target_turn=_turn(3, text="Target about CRM"),
        recent_history=[_turn(1, text="Mention Bitrix"), _turn(2, text="Then invoice")],
        turns_to_summarize=[],
    )
    prompt = chunk.format_for_prompt()
    assert "[HISTORY_SUMMARY]" not in prompt
    assert "[HISTORY]" in prompt
    assert "Mention Bitrix" in prompt
    assert "Then invoice" in prompt
    assert "[TARGET] [SPEAKER_02, 30s]: Target about CRM" in prompt


def test_history_turn_chunk_format_with_summary() -> None:
    chunk = HistoryTurnChunk(
        target_turn=_turn(10, text="Current turn"),
        recent_history=[_turn(i) for i in range(5, 10)],
        turns_to_summarize=[_turn(i) for i in range(5)],
        summary_text="Ранее обсуждали Bitrix24 и CRM.",
    )
    prompt = chunk.format_for_prompt()
    assert prompt.startswith("[HISTORY_SUMMARY]\nРанее обсуждали Bitrix24 и CRM.")
    assert "[HISTORY]" in prompt
    assert "turn-05" in prompt or "Text for turn-05" in prompt
    assert "[TARGET]" in prompt
    assert "Current turn" in prompt
    assert chunk.needs_summary is True
    assert chunk.summarized_turn_ids == [f"turn-{i:02d}" for i in range(5)]


def test_history_defaults_match_plan() -> None:
    assert HISTORY_FULL_THRESHOLD == 10
    assert HISTORY_RECENT_FULL == 5
