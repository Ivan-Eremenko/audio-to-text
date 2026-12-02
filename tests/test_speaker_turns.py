"""Tests for speaker turn construction and mention mapping."""

from __future__ import annotations

import pytest

from src.contracts.transcript import MeetingTranscript, TranscriptSegment
from src.datasets.turns import (
    TurnBuildConfig,
    build_speaker_turns,
    find_turn_for_id,
    map_mention_to_segment_ids,
)


def _transcript(segments: list[TranscriptSegment]) -> MeetingTranscript:
    return MeetingTranscript(
        transcript_id="demo",
        duration_sec=max(segment.end_time for segment in segments),
        segments=segments,
    )


def test_same_speaker_consecutive_segments_merge() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="первая часть",
                start_time=0.0,
                end_time=2.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="вторая часть",
                start_time=2.0,
                end_time=4.0,
                speaker_label="Speaker_1",
            ),
        ]
    )
    turns = build_speaker_turns(transcript, sample_id="demo")
    assert len(turns) == 1
    assert turns[0].text == "первая часть вторая часть"
    assert [segment.segment_id for segment in turns[0].segments] == ["0", "1"]


def test_speaker_change_creates_new_turn() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="спикер один",
                start_time=0.0,
                end_time=2.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="спикер два",
                start_time=2.0,
                end_time=4.0,
                speaker_label="Speaker_2",
            ),
        ]
    )
    turns = build_speaker_turns(transcript, sample_id="demo")
    assert len(turns) == 2
    assert turns[0].speaker_label == "Speaker_1"
    assert turns[1].speaker_label == "Speaker_2"


def test_gap_greater_than_max_gap_sec_creates_new_turn() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="до паузы",
                start_time=0.0,
                end_time=2.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="после паузы",
                start_time=6.0,
                end_time=8.0,
                speaker_label="Speaker_1",
            ),
        ]
    )
    config = TurnBuildConfig(max_gap_sec=3.0)
    turns = build_speaker_turns(transcript, sample_id="demo", config=config)
    assert len(turns) == 2


def test_duration_greater_than_max_turn_sec_creates_new_turn() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="начало",
                start_time=0.0,
                end_time=30.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="продолжение",
                start_time=30.0,
                end_time=70.0,
                speaker_label="Speaker_1",
            ),
        ]
    )
    config = TurnBuildConfig(max_turn_sec=60.0)
    turns = build_speaker_turns(transcript, sample_id="demo", config=config)
    assert len(turns) == 2


def test_empty_text_segments_are_skipped() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="   ",
                start_time=0.0,
                end_time=1.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="содержательный текст",
                start_time=1.0,
                end_time=3.0,
                speaker_label="Speaker_1",
            ),
        ]
    )
    turns = build_speaker_turns(transcript, sample_id="demo")
    assert len(turns) == 1
    assert [segment.segment_id for segment in turns[0].segments] == ["1"]


def test_turn_contains_ordered_segment_ids() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="a",
                text="alpha",
                start_time=0.0,
                end_time=1.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="b",
                text="beta",
                start_time=1.0,
                end_time=2.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="c",
                text="gamma",
                start_time=2.0,
                end_time=3.0,
                speaker_label="Speaker_1",
            ),
        ]
    )
    turns = build_speaker_turns(transcript, sample_id="demo")
    assert [segment.segment_id for segment in turns[0].segments] == ["a", "b", "c"]
    assert [segment.position for segment in turns[0].segments] == [0, 1, 2]


def test_char_offsets_map_segments_into_joined_text() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="abc",
                start_time=0.0,
                end_time=1.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="def",
                start_time=1.0,
                end_time=2.0,
                speaker_label="Speaker_1",
            ),
        ]
    )
    turns = build_speaker_turns(transcript, sample_id="demo")
    turn = turns[0]
    assert turn.text == "abc def"
    assert turn.segments[0].text_start_char == 0
    assert turn.segments[0].text_end_char == 3
    assert turn.segments[1].text_start_char == 4
    assert turn.segments[1].text_end_char == 7


def test_mention_spanning_two_segments_maps_to_both_ids() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="акт",
                start_time=0.0,
                end_time=1.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="сверки",
                start_time=1.0,
                end_time=2.0,
                speaker_label="Speaker_1",
            ),
        ]
    )
    turn = build_speaker_turns(transcript, sample_id="demo")[0]
    segment_ids = map_mention_to_segment_ids(turn=turn, mention_text="акт сверки")
    assert segment_ids == ["0", "1"]


def test_turn_ids_are_deterministic() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="один",
                start_time=0.0,
                end_time=1.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="два",
                start_time=1.0,
                end_time=2.0,
                speaker_label="Speaker_2",
            ),
        ]
    )
    first = build_speaker_turns(transcript, sample_id="purchase_meeting")
    second = build_speaker_turns(transcript, sample_id="purchase_meeting")
    assert [turn.turn_id for turn in first] == [turn.turn_id for turn in second]
    assert first[0].turn_id == "turn_purchase_meeting_0000"


def test_find_turn_for_id_raises_for_unknown_turn() -> None:
    transcript = _transcript(
        [
            TranscriptSegment(
                segment_id="0",
                text="текст",
                start_time=0.0,
                end_time=1.0,
                speaker_label="Speaker_1",
            )
        ]
    )
    turns = build_speaker_turns(transcript, sample_id="demo")
    with pytest.raises(KeyError, match="missing"):
        find_turn_for_id(turns, "turn_missing_0000")
