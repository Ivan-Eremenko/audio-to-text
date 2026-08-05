"""Tests for LLM history summarizer input selection."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.contracts.entities import ChunkExtractionResult
from src.llm.experiments_config import ExperimentSpec
from src.llm.providers.base import ChatMessage, CompletionResult
from src.ner.chunking import HistoryTurnChunk, TurnChunk, TurnSegmentPayload
from src.ner.history_summarizer import HistorySummaryResult, summarize_turns
from src.ner.writer import extract_chunk_with_history


def _turn(index: int) -> TurnChunk:
    turn_id = f"turn-{index:02d}"
    return TurnChunk(
        sample_id="sample",
        turn_id=turn_id,
        turn_text=f"Text {turn_id}",
        speaker_label="SPEAKER_01",
        start_time=float(index),
        end_time=float(index + 1),
        segments=[
            TurnSegmentPayload(
                segment_id=f"seg-{turn_id}",
                speaker_label="SPEAKER_01",
                start_time=float(index),
                end_time=float(index + 1),
                text=f"Text {turn_id}",
            )
        ],
    )


class _RecordingProvider:
    def __init__(self, content: str | list[str]) -> None:
        self.responses = [content] if isinstance(content, str) else list(content)
        self.calls: list[list[ChatMessage]] = []
        self.last_max_tokens: int | None = None
        self._index = 0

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
        self.calls.append(messages)
        self.last_max_tokens = max_tokens
        content = self.responses[min(self._index, len(self.responses) - 1)]
        self._index += 1
        return CompletionResult(
            content=content,
            model=model,
            latency_sec=0.01,
            prompt_tokens=3,
            completion_tokens=2,
            total_tokens=5,
        )


class _TruncatingThenOkProvider:
    """First completion truncated; second returns a short valid summary."""

    def __init__(self) -> None:
        self.calls = 0

    def complete_chat(self, **kwargs: Any) -> CompletionResult:
        self.calls += 1
        if self.calls == 1:
            return CompletionResult(
                content='{"summary": "очень длинное начало',
                model=kwargs["model"],
                latency_sec=0.01,
                raw_response={
                    "choices": [{"finish_reason": "length", "message": {}}]
                },
            )
        return CompletionResult(
            content='{"summary": "Сжатое резюме про CRM."}',
            model=kwargs["model"],
            latency_sec=0.01,
            raw_response={"choices": [{"finish_reason": "stop", "message": {}}]},
        )


def _experiment() -> ExperimentSpec:
    return ExperimentSpec(
        experiment_id="E5",
        model_id="fake-model",
        prompt_version="writer-v3.3-history-context",
        runtime="lm_studio",
        so_mode="prompt_pydantic_repair",
        description="test",
        temperature=0.0,
        max_tokens=500,
        use_json_object_format=False,
        disable_thinking=False,
    )


def test_summarize_turns_sends_only_older_turns() -> None:
    older = [_turn(i) for i in range(5)]
    provider = _RecordingProvider('{"summary": "Краткое резюме диалога."}')
    summary, completions = summarize_turns(
        older,
        provider=provider,
        experiment=_experiment(),
    )
    assert summary == "Краткое резюме диалога."
    assert len(completions) == 1
    assert len(provider.calls) == 1
    user = provider.calls[0][1].content
    assert "Text turn-00" in user
    assert "Text turn-04" in user
    assert "turn-05" not in user
    assert "Previous summary" not in user
    assert "HARD LIMIT" in user


def test_summarize_turns_merges_previous_summary() -> None:
    older = [_turn(i) for i in range(5, 10)]
    provider = _RecordingProvider('{"summary": "Обновлённое резюме."}')
    summary, _ = summarize_turns(
        older,
        provider=provider,
        experiment=_experiment(),
        previous_summary="Старое резюме про CRM.",
    )
    assert summary == "Обновлённое резюме."
    user = provider.calls[0][1].content
    assert "Previous summary" in user
    assert "Старое резюме про CRM." in user
    assert "New turns to fold" in user
    assert "Text turn-05" in user
    assert "Text turn-09" in user


def test_extract_chunk_with_history_uses_summary_in_prompt() -> None:
    chunk = HistoryTurnChunk(
        target_turn=_turn(10),
        recent_history=[_turn(i) for i in range(5, 10)],
        turns_to_summarize=[_turn(i) for i in range(5)],
        summary_text="Старая история про CRM.",
    )
    provider = _RecordingProvider(
        ChunkExtractionResult(
            chunk_id="ignored",
            transcript_segment_ids=["seg-turn-10"],
            entities=[],
        ).model_dump_json()
    )
    result, _ = extract_chunk_with_history(
        chunk,
        provider=provider,
        experiment=_experiment(),
    )
    assert result.chunk_id == "turn-10"
    user = provider.calls[0][1].content
    assert "[HISTORY_SUMMARY]" in user
    assert "Старая история про CRM." in user
    assert "[HISTORY]" in user
    assert "[TARGET]" in user


def test_history_summary_result_schema() -> None:
    parsed = HistorySummaryResult.model_validate({"summary": "ok"})
    assert parsed.summary == "ok"


def test_summarize_turns_uses_default_max_tokens() -> None:
    older = [_turn(i) for i in range(3)]
    provider = _RecordingProvider('{"summary": "Кратко."}')
    summarize_turns(older, provider=provider, experiment=_experiment())
    assert provider.last_max_tokens == 1200


def test_summarize_turns_respects_explicit_max_tokens() -> None:
    older = [_turn(i) for i in range(2)]
    provider = _RecordingProvider('{"summary": "Кратко."}')
    summarize_turns(
        older,
        provider=provider,
        experiment=_experiment(),
        max_tokens=900,
    )
    assert provider.last_max_tokens == 900


def test_summarize_turns_compresses_oversized_summary() -> None:
    long_summary = "А" * 2000
    provider = _RecordingProvider(
        [
            json.dumps({"summary": long_summary}, ensure_ascii=False),
            '{"summary": "Короткое резюме."}',
        ]
    )
    summary, completions = summarize_turns(
        [_turn(0)],
        provider=provider,
        experiment=_experiment(),
        max_chars=100,
    )
    assert summary == "Короткое резюме."
    assert len(completions) == 2
    assert "Compress" in provider.calls[1][1].content or "compress" in provider.calls[1][0].content.lower()


def test_summarize_turns_retries_after_truncation() -> None:
    provider = _TruncatingThenOkProvider()
    # allow_repair makes call_llm_with_so retry the same truncated body once;
    # provider returns short JSON from the second call onward.
    summary, completions = summarize_turns(
        [_turn(0), _turn(1)],
        provider=provider,
        experiment=_experiment(),
    )
    assert summary == "Сжатое резюме про CRM."
    assert len(completions) >= 1


def test_summarize_turns_caps_previous_summary_input() -> None:
    older = [_turn(i) for i in range(2)]
    provider = _RecordingProvider('{"summary": "ok"}')
    previous = "Б" * 500
    summarize_turns(
        older,
        provider=provider,
        experiment=_experiment(),
        previous_summary=previous,
        max_chars=100,
    )
    user = provider.calls[0][1].content
    assert "Б" * 500 not in user
    assert len(user) < len(previous) + 500


def test_call_llm_with_so_reports_truncation() -> None:
    from src.llm.structured_output import call_llm_with_so

    class _TruncatingProvider:
        def complete_chat(self, **kwargs: Any) -> CompletionResult:
            return CompletionResult(
                content='{"summary": "обрезано',
                model=kwargs["model"],
                latency_sec=0.01,
                raw_response={
                    "choices": [{"finish_reason": "length", "message": {}}]
                },
            )

    with pytest.raises(ValueError, match="truncated at max_tokens=800"):
        call_llm_with_so(
            _TruncatingProvider(),
            model="fake",
            messages=[ChatMessage(role="user", content="x")],
            schema_model=HistorySummaryResult,
            max_tokens=800,
            allow_repair=False,
        )
