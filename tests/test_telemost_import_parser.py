"""Unit tests for Yandex Telemost TXT → MeetingTranscript parser."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from apps.meetings.telemost_import import TelemostParseError, parse_telemost_txt

FIXTURE_PATH = Path("tests/fixtures/telemost_standup_bi.txt")


def test_parse_telemost_fixture_speakers_times_and_date() -> None:
    transcript = parse_telemost_txt(
        FIXTURE_PATH.read_text(encoding="utf-8"),
        source_filename=FIXTURE_PATH.name,
    )

    assert transcript.transcript_id == "telemost_standup_bi"
    assert transcript.language == "ru"
    assert transcript.metadata["meeting_date"] == "2026-07-29"
    assert transcript.metadata["meeting_time"] == "09:19"
    assert transcript.diarization is not None
    assert transcript.diarization.metadata.get("mode") == "telemost_import"
    assert transcript.diarization.speaker_count == 4

    labels = [seg.speaker_label for seg in transcript.segments]
    assert labels == [
        "Евгения Бедило",
        "Евгения Бедило",
        "Артем Морозов",
        "Артем Морозов",
        "Владимир И. (голос 1)",
        "Ирина Федорова",
    ]

    assert transcript.segments[0].start_time == 5.0
    assert transcript.segments[0].end_time == 9.0
    assert transcript.segments[1].start_time == 9.0
    assert transcript.segments[1].end_time == 20.0
    assert transcript.segments[-1].start_time == 35.0
    assert transcript.segments[-1].end_time == 37.0
    assert transcript.duration_sec == 37.0
    assert transcript.segments[0].segment_id == "seg_0001"
    assert "пилотн" in transcript.segments[0].text


def test_parse_telemost_speaker_n_without_header() -> None:
    text = (
        "Speaker_1:\n"
        "[0:00:01] Hello there.\n"
        "\n"
        "Speaker_2:\n"
        "[00:00:05] Second speaker line.\n"
    )
    transcript = parse_telemost_txt(text, transcript_id="asr_telemost")
    assert transcript.transcript_id == "asr_telemost"
    assert [s.speaker_label for s in transcript.segments] == [
        "Speaker_1",
        "Speaker_2",
    ]
    assert transcript.segments[0].start_time == 1.0
    assert transcript.segments[0].end_time == 5.0
    assert "meeting_date" not in transcript.metadata


def test_parse_telemost_rejects_empty_and_broken() -> None:
    with pytest.raises(TelemostParseError, match="No Telemost segments"):
        parse_telemost_txt("just a disclaimer line\n")

    with pytest.raises(TelemostParseError, match="before any speaker"):
        parse_telemost_txt("[00:00:01] orphan utterance\n")

    with pytest.raises(TelemostParseError, match="Invalid timestamp"):
        parse_telemost_txt("Name:\n[00:99:01] bad minutes\n")


def test_parse_telemost_meeting_date_iso_roundtrip() -> None:
    transcript = parse_telemost_txt(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert date.fromisoformat(transcript.metadata["meeting_date"]) == date(
        2026, 7, 29
    )
