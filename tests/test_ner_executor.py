"""Focused tests for the DB-to-writer live NER executor."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from django.core.management import call_command

from apps.analysis.models import EntityMention, MeetingAnalysisState
from apps.analysis.ner_executor import (
    LiveNerExecutorError,
    build_db_history_turn_chunks,
    build_db_turn_chunks,
    build_db_windowed_turn_chunks,
    prediction_rows_from_chunk_result,
    run_live_ner_for_meeting,
)
from apps.diarization.models import SpeakerTurn, SpeakerTurnSegment, TranscriptSegment
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project
from src.contracts.entities import ChunkExtractionResult, EntityMentionCandidate
from src.llm.providers.base import ChatMessage, CompletionResult

SAMPLE_PATH = Path("tests/fixtures/samples/Demo_meeting.json")


def _call_command(name: str, *args: object, **options: object) -> None:
    call_command(name, *args, stdout=StringIO(), stderr=StringIO(), **options)


def _import_transcript(**options: object) -> Meeting:
    options.setdefault("project", "NER Executor Project")
    sample_id = str(options.get("sample_id") or "demo_meeting")
    _call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        **options,
    )
    return Meeting.objects.get(sample_id=sample_id)


def _empty_meeting() -> Meeting:
    project = Project.objects.create(name="Empty NER Project")
    return Meeting.objects.create(
        project=project,
        title="Empty meeting",
        sample_id="empty_meeting",
    )


def _seed_ordered_turns(meeting: Meeting) -> list[SpeakerTurn]:
    speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="SPEAKER_01",
    )
    turns: list[SpeakerTurn] = []
    specs = [
        ("turn-b", 10.0, 12.0, "Second turn talking about CRM"),
        ("turn-a", 1.0, 3.0, "First turn mentions Bitrix24"),
        ("turn-c", 20.0, 22.0, "Third turn about invoice"),
        ("turn-empty", 30.0, 31.0, "   "),
    ]
    for source_turn_id, start_s, end_s, text in specs:
        turn = SpeakerTurn.objects.create(
            meeting=meeting,
            meeting_speaker=speaker,
            source_turn_id=source_turn_id,
            start_s=start_s,
            end_s=end_s,
            text=text,
        )
        segment = TranscriptSegment.objects.create(
            meeting=meeting,
            meeting_speaker=speaker,
            source_segment_id=f"seg-{source_turn_id}",
            start_s=start_s,
            end_s=end_s,
            text=text,
        )
        SpeakerTurnSegment.objects.create(
            speaker_turn=turn,
            transcript_segment=segment,
            position=0,
        )
        turns.append(turn)
    return turns


class _FakeProvider:
    """Minimal LLMProvider stand-in; writer is monkeypatched in tests."""

    def complete_chat(
        self,
        *,
        model: str,
        messages: list[ChatMessage],
        temperature: float = 0.1,
        max_tokens: int = 2500,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> CompletionResult:
        raise AssertionError("Fake provider must not be called when writer is patched")


def _fake_completion() -> CompletionResult:
    return CompletionResult(
        content="{}",
        model="fake-model",
        latency_sec=0.05,
        prompt_tokens=10,
        completion_tokens=5,
        total_tokens=15,
    )


def _candidate_for_turn(turn_id: str, mention_text: str = "CRM") -> EntityMentionCandidate:
    return EntityMentionCandidate(
        segment_id=f"seg-{turn_id}",
        speaker_label="SPEAKER_01",
        start_time=1.0,
        end_time=2.0,
        mention_text=mention_text,
        normalized_name=mention_text,
        category="system",
        confidence=0.91,
        needs_human_review=False,
        coref_resolved=False,
        canonical_name_hint="Bitrix24",
        context_evidence="mentioned in turn",
    )


def _seed_many_turns(meeting: Meeting, count: int) -> list[SpeakerTurn]:
    speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="SPEAKER_01",
    )
    turns: list[SpeakerTurn] = []
    for index in range(count):
        source_turn_id = f"turn-{index:02d}"
        start_s = float(index * 10)
        end_s = start_s + 2.0
        text = f"Turn {index} talking about system CRM"
        turn = SpeakerTurn.objects.create(
            meeting=meeting,
            meeting_speaker=speaker,
            source_turn_id=source_turn_id,
            start_s=start_s,
            end_s=end_s,
            text=text,
        )
        segment = TranscriptSegment.objects.create(
            meeting=meeting,
            meeting_speaker=speaker,
            source_segment_id=f"seg-{source_turn_id}",
            start_s=start_s,
            end_s=end_s,
            text=text,
        )
        SpeakerTurnSegment.objects.create(
            speaker_turn=turn,
            transcript_segment=segment,
            position=0,
        )
        turns.append(turn)
    return turns


@pytest.mark.django_db
def test_build_db_history_turn_chunks_splits_at_threshold() -> None:
    meeting = _empty_meeting()
    _seed_many_turns(meeting, 16)

    history = build_db_history_turn_chunks(meeting, limit_turns=None)
    assert len(history) == 16

    early = history[5]
    assert early.target_turn.turn_id == "turn-05"
    assert early.needs_summary is False
    assert [chunk.turn_id for chunk in early.recent_history] == [
        f"turn-{i:02d}" for i in range(5)
    ]
    assert early.turns_to_summarize == []

    first_fold = history[10]
    assert first_fold.target_turn.turn_id == "turn-10"
    assert first_fold.needs_summary is True
    assert [chunk.turn_id for chunk in first_fold.turns_to_summarize] == [
        f"turn-{i:02d}" for i in range(5)
    ]
    assert [chunk.turn_id for chunk in first_fold.recent_history] == [
        f"turn-{i:02d}" for i in range(5, 10)
    ]

    accumulating = history[12]
    assert accumulating.target_turn.turn_id == "turn-12"
    assert accumulating.needs_summary is False
    assert [chunk.turn_id for chunk in accumulating.recent_history] == [
        f"turn-{i:02d}" for i in range(5, 12)
    ]

    second_fold = history[15]
    assert second_fold.target_turn.turn_id == "turn-15"
    assert second_fold.needs_summary is True
    assert [chunk.turn_id for chunk in second_fold.turns_to_summarize] == [
        f"turn-{i:02d}" for i in range(5, 10)
    ]
    assert [chunk.turn_id for chunk in second_fold.recent_history] == [
        f"turn-{i:02d}" for i in range(10, 15)
    ]


@pytest.mark.django_db
def test_run_live_ner_history_mode_calls_summarizer_when_needed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _empty_meeting()
    _seed_many_turns(meeting, 16)

    summarize_calls: list[dict[str, object]] = []
    extract_summary_by_turn: dict[str, str | None] = {}

    def fake_summarize(
        turns,
        *,
        provider,
        experiment,
        previous_summary=None,
        on_completion=None,
        max_tokens=None,
    ):
        summarize_calls.append(
            {
                "turn_ids": [turn.turn_id for turn in turns],
                "previous_summary": previous_summary,
            }
        )
        if previous_summary:
            return "Updated summary", [_fake_completion()]
        return "Summary of older turns", [_fake_completion()]

    def fake_extract_history(chunk, *, provider, experiment, on_completion=None):
        extract_summary_by_turn[chunk.target_turn.turn_id] = chunk.summary_text
        if chunk.target_turn.turn_id == "turn-10":
            assert chunk.needs_summary is True
            assert chunk.summary_text == "Summary of older turns"
            assert "[HISTORY_SUMMARY]" in chunk.format_for_prompt()
        elif chunk.target_turn.turn_id == "turn-12":
            assert chunk.needs_summary is False
            assert chunk.summary_text == "Summary of older turns"
            assert "[HISTORY_SUMMARY]" in chunk.format_for_prompt()
            assert len(chunk.recent_history) == 7
        elif chunk.target_turn.turn_id == "turn-15":
            assert chunk.needs_summary is True
            assert chunk.summary_text == "Updated summary"
        elif int(chunk.target_turn.turn_id.split("-")[1]) < 10:
            assert chunk.summary_text is None
        turn = chunk.target_turn
        result = ChunkExtractionResult(
            chunk_id=turn.turn_id,
            transcript_segment_ids=[segment.segment_id for segment in turn.segments],
            entities=[_candidate_for_turn(turn.turn_id, mention_text="CRM")],
        )
        return result, [_fake_completion()]

    monkeypatch.setattr("apps.analysis.ner_executor.summarize_turns", fake_summarize)
    monkeypatch.setattr(
        "apps.analysis.ner_executor.extract_chunk_with_history",
        fake_extract_history,
    )

    outcome = run_live_ner_for_meeting(
        meeting,
        experiment_id="E5",
        pipeline_version="web-live-ner-v1",
        context_mode="history",
        limit_turns=16,
        provider=_FakeProvider(),
    )

    assert outcome.metadata.context_mode == "history"
    assert outcome.metadata.summary_used is True
    assert outcome.metadata.chunks_processed == 16
    # Fold at preceding=10 and preceding=15 only (not on every later target).
    assert len(summarize_calls) == 2
    assert summarize_calls[0] == {
        "turn_ids": [f"turn-{i:02d}" for i in range(5)],
        "previous_summary": None,
    }
    assert summarize_calls[1] == {
        "turn_ids": [f"turn-{i:02d}" for i in range(5, 10)],
        "previous_summary": "Summary of older turns",
    }
    assert extract_summary_by_turn["turn-12"] == "Summary of older turns"
    assert extract_summary_by_turn["turn-15"] == "Updated summary"
    # 2 summarizer + 16 writer completions
    assert outcome.metadata.prompt_tokens == (16 + 2) * 10


@pytest.mark.django_db
def test_run_live_ner_window_mode_still_uses_windowed_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _empty_meeting()
    _seed_ordered_turns(meeting)

    def fake_extract_windowed(chunk, *, provider, experiment, on_completion=None):
        turn = chunk.target_turn
        result = ChunkExtractionResult(
            chunk_id=turn.turn_id,
            transcript_segment_ids=[segment.segment_id for segment in turn.segments],
            entities=[_candidate_for_turn(turn.turn_id, mention_text="CRM")],
        )
        return result, [_fake_completion()]

    monkeypatch.setattr(
        "apps.analysis.ner_executor.extract_chunk_windowed",
        fake_extract_windowed,
    )

    outcome = run_live_ner_for_meeting(
        meeting,
        experiment_id="E2",
        pipeline_version="web-live-ner-v1",
        context_mode="window",
        context_window=1,
        limit_turns=1,
        provider=_FakeProvider(),
    )

    assert outcome.metadata.context_mode == "window"
    assert outcome.metadata.summary_used is False
    assert outcome.run.mentions_created == 1


@pytest.mark.django_db
def test_build_db_turn_chunks_maps_fields_and_skips_empty() -> None:
    meeting = _empty_meeting()
    _seed_ordered_turns(meeting)

    chunks = build_db_turn_chunks(meeting)

    assert [chunk.turn_id for chunk in chunks] == ["turn-a", "turn-b", "turn-c"]
    first = chunks[0]
    assert first.sample_id == "empty_meeting"
    assert first.speaker_label == "SPEAKER_01"
    assert first.start_time == 1.0
    assert first.end_time == 3.0
    assert first.turn_text == "First turn mentions Bitrix24"
    assert [segment.segment_id for segment in first.segments] == ["seg-turn-a"]


@pytest.mark.django_db
def test_build_db_windowed_turn_chunks_respects_window_and_limit() -> None:
    meeting = _empty_meeting()
    _seed_ordered_turns(meeting)

    windowed = build_db_windowed_turn_chunks(
        meeting,
        window_size=1,
        limit_turns=2,
    )

    assert len(windowed) == 2
    assert windowed[0].target_turn.turn_id == "turn-a"
    assert [chunk.turn_id for chunk in windowed[0].preceding_turns] == []
    assert [chunk.turn_id for chunk in windowed[0].following_turns] == ["turn-b"]

    assert windowed[1].target_turn.turn_id == "turn-b"
    assert [chunk.turn_id for chunk in windowed[1].preceding_turns] == ["turn-a"]
    assert [chunk.turn_id for chunk in windowed[1].following_turns] == ["turn-c"]


@pytest.mark.django_db
def test_limit_turns_is_deterministic_after_ordering() -> None:
    meeting = _empty_meeting()
    _seed_ordered_turns(meeting)

    chunks = build_db_turn_chunks(meeting, limit_turns=1)
    assert [chunk.turn_id for chunk in chunks] == ["turn-a"]


def test_prediction_rows_from_chunk_result_preserves_fields() -> None:
    candidate = _candidate_for_turn("turn-a")
    result = ChunkExtractionResult(
        chunk_id="turn-a",
        transcript_segment_ids=["seg-turn-a"],
        entities=[candidate],
    )

    rows = prediction_rows_from_chunk_result(
        experiment_id="E2",
        sample_id="empty_meeting",
        model_id="qwen/qwen3.5-9b",
        turn_id="turn-a",
        chunk_id="turn-a",
        chunk_result=result,
    )

    assert len(rows) == 1
    row = rows[0]
    assert row["experiment_id"] == "E2"
    assert row["sample_id"] == "empty_meeting"
    assert row["model_id"] == "qwen/qwen3.5-9b"
    assert row["turn_id"] == "turn-a"
    assert row["chunk_id"] == "turn-a"
    assert row["mention_text"] == "CRM"
    assert row["category"] == "system"
    assert row["confidence"] == 0.91
    assert row["needs_human_review"] is False
    assert row["canonical_name_hint"] == "Bitrix24"
    assert row["context_evidence"] == "mentioned in turn"


@pytest.mark.django_db
def test_empty_meeting_raises_without_creating_mentions() -> None:
    meeting = _empty_meeting()

    with pytest.raises(LiveNerExecutorError, match="No usable speaker turns"):
        run_live_ner_for_meeting(
            meeting,
            experiment_id="E2",
            pipeline_version="web-live-ner-v1",
            provider=_FakeProvider(),
        )

    assert EntityMention.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_unknown_experiment_id_raises_domain_error() -> None:
    meeting = _empty_meeting()
    _seed_ordered_turns(meeting)

    with pytest.raises(LiveNerExecutorError, match="Unknown experiment"):
        run_live_ner_for_meeting(
            meeting,
            experiment_id="E-DOES-NOT-EXIST",
            pipeline_version="web-live-ner-v1",
            provider=_FakeProvider(),
        )


@pytest.mark.django_db
def test_run_live_ner_persists_mentions_via_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    meeting = _empty_meeting()
    _seed_ordered_turns(meeting)

    def fake_extract_chunk(chunk, *, provider, experiment, on_completion=None):
        result = ChunkExtractionResult(
            chunk_id=chunk.turn_id,
            transcript_segment_ids=[segment.segment_id for segment in chunk.segments],
            entities=[_candidate_for_turn(chunk.turn_id, mention_text="CRM")],
        )
        return result, [_fake_completion()]

    def fake_extract_windowed(chunk, *, provider, experiment, on_completion=None):
        turn = chunk.target_turn
        result = ChunkExtractionResult(
            chunk_id=turn.turn_id,
            transcript_segment_ids=[segment.segment_id for segment in turn.segments],
            entities=[_candidate_for_turn(turn.turn_id, mention_text="CRM")],
        )
        return result, [_fake_completion()]

    monkeypatch.setattr(
        "apps.analysis.ner_executor.extract_chunk",
        fake_extract_chunk,
    )
    monkeypatch.setattr(
        "apps.analysis.ner_executor.extract_chunk_windowed",
        fake_extract_windowed,
    )

    outcome = run_live_ner_for_meeting(
        meeting,
        experiment_id="E2",
        pipeline_version="web-live-ner-v1",
        review_threshold=0.7,
        context_mode="window",
        context_window=1,
        limit_turns=2,
        provider=_FakeProvider(),
    )

    meeting.analysis_state.refresh_from_db()
    mentions = list(EntityMention.objects.filter(meeting=meeting).order_by("created_at"))

    assert outcome.run.mentions_created == 2
    assert outcome.metadata.chunks_total == 2
    assert outcome.metadata.chunks_processed == 2
    assert outcome.metadata.experiment_id == "E2"
    assert outcome.metadata.model_id
    assert outcome.metadata.context_window == 1
    assert outcome.metadata.limit_turns == 2
    assert outcome.metadata.prompt_tokens == 20
    assert len(mentions) == 2
    assert {mention.mention_text for mention in mentions} == {"CRM"}
    assert meeting.analysis_state.ner_status in {
        MeetingAnalysisState.NerStatus.DONE,
        MeetingAnalysisState.NerStatus.REVIEW,
    }


@pytest.mark.django_db
def test_run_live_ner_uses_imported_transcript_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    meeting = _import_transcript()
    first_turn = (
        SpeakerTurn.objects.filter(meeting=meeting)
        .exclude(text="")
        .order_by("start_s", "source_turn_id")
        .first()
    )
    assert first_turn is not None

    def fake_extract_windowed(chunk, *, provider, experiment, on_completion=None):
        turn = chunk.target_turn
        segment_id = (
            turn.segments[0].segment_id if turn.segments else first_turn.source_turn_id
        )
        candidate = EntityMentionCandidate(
            segment_id=segment_id,
            mention_text="CRM",
            normalized_name="CRM",
            category="system",
            confidence=0.95,
            canonical_name_hint="Bitrix24",
            context_evidence="import smoke",
        )
        result = ChunkExtractionResult(
            chunk_id=turn.turn_id,
            transcript_segment_ids=[segment_id],
            entities=[candidate],
        )
        return result, [_fake_completion()]

    monkeypatch.setattr(
        "apps.analysis.ner_executor.extract_chunk_windowed",
        fake_extract_windowed,
    )

    outcome = run_live_ner_for_meeting(
        meeting,
        experiment_id="E2",
        pipeline_version="web-live-ner-imported",
        context_mode="window",
        context_window=1,
        limit_turns=1,
        provider=_FakeProvider(),
    )

    assert outcome.run.mentions_created == 1
    assert outcome.metadata.chunks_processed == 1
    mention = EntityMention.objects.get(meeting=meeting)
    assert mention.speaker_turn_id == first_turn.id
    assert mention.pipeline_version == "web-live-ner-imported"


@pytest.mark.django_db
def test_writer_failure_is_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    meeting = _empty_meeting()
    _seed_ordered_turns(meeting)

    def boom(*args, **kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr("apps.analysis.ner_executor.extract_chunk_windowed", boom)

    with pytest.raises(LiveNerExecutorError, match="provider unavailable"):
        run_live_ner_for_meeting(
            meeting,
            experiment_id="E2",
            pipeline_version="web-live-ner-v1",
            context_mode="window",
            context_window=1,
            limit_turns=1,
            provider=_FakeProvider(),
        )

    assert EntityMention.objects.filter(meeting=meeting).count() == 0
    assert MeetingAnalysisState.objects.filter(meeting=meeting).count() == 0
