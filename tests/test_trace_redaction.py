"""Tests for deterministic trace payload redaction."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from src.observability.redaction import redact_payload
from src.observability.sinks.jsonl import JsonlTraceSink
from src.observability.trace import AgentTrace, TraceConfig


def test_debug_full_preserves_nested_payload() -> None:
    payload = {
        "text": "secret transcript",
        "meta": {"prompt": "do something", "segment_count": 4},
        "items": ["a", "b"],
    }
    result = redact_payload(payload, mode="debug_full")
    assert result == payload


def test_debug_full_preserves_metrics() -> None:
    payload = {"latency_sec": 1.23, "token_count": 42, "status": "ok"}
    result = redact_payload(payload, mode="debug_full")
    assert result == payload


def test_debug_redacted_redacts_top_level_sensitive_fields() -> None:
    payload = {"transcript": "hello world", "segment_count": 3}
    result = redact_payload(payload, mode="debug_redacted")
    assert result["transcript"] == "<redacted:text chars=11>"
    assert result["segment_count"] == 3


def test_debug_redacted_redacts_nested_sensitive_fields() -> None:
    payload = {
        "meta": {
            "prompt": "nested prompt",
            "chunk_id": "c1",
        }
    }
    result = redact_payload(payload, mode="debug_redacted")
    assert result["meta"]["prompt"] == "<redacted:text chars=13>"
    assert result["meta"]["chunk_id"] == "c1"


def test_debug_redacted_truncates_long_non_sensitive_strings() -> None:
    long_text = "x" * 50
    payload = {"context": long_text}
    result = redact_payload(payload, mode="debug_redacted", max_text_chars=10)
    assert result["context"] == "x" * 10 + "…"


def test_debug_redacted_preserves_primitives() -> None:
    payload = {
        "count": 7,
        "ok": True,
        "missing": None,
        "ratio": 0.5,
    }
    result = redact_payload(payload, mode="debug_redacted")
    assert result == payload


def test_debug_redacted_does_not_mutate_input() -> None:
    payload = {
        "transcript": "secret",
        "nested": {"prompt": "hidden"},
    }
    original = copy.deepcopy(payload)
    redact_payload(payload, mode="debug_redacted")
    assert payload == original


def test_debug_redacted_redacts_sensitive_nested_objects() -> None:
    payload = {"transcript": {"lines": ["one", "two"]}}
    result = redact_payload(payload, mode="debug_redacted")
    assert result["transcript"] == "<redacted:text>"


def test_metrics_only_preserves_metrics_and_safe_metadata() -> None:
    payload = {
        "model_id": "qwen3-8b",
        "segment_count": 3,
        "latency_sec": 0.42,
        "status": "ok",
        "validation_status": "passed",
        "transcript": "should disappear",
        "notes": "unknown short text",
    }
    result = redact_payload(payload, mode="metrics_only")
    assert result["model_id"] == "qwen3-8b"
    assert result["segment_count"] == 3
    assert result["latency_sec"] == 0.42
    assert result["status"] == "ok"
    assert result["validation_status"] == "passed"
    assert result["transcript"] == "<redacted:text chars=16>"
    assert result["notes"] == "<redacted:text chars=18>"


def test_metrics_only_redacts_nested_text_like_fields() -> None:
    payload = {
        "meta": {
            "prompt": "nested",
            "chunk_id": "c42",
            "raw_output": {"text": "deep"},
        }
    }
    result = redact_payload(payload, mode="metrics_only")
    assert result["meta"]["prompt"] == "<redacted:text chars=6>"
    assert result["meta"]["chunk_id"] == "c42"
    assert result["meta"]["raw_output"] == "<redacted:text>"


def test_metrics_only_redacts_unknown_long_strings() -> None:
    long_text = "z" * 100
    payload = {"description": long_text}
    result = redact_payload(payload, mode="metrics_only", max_text_chars=20)
    assert result["description"] == "<redacted:text chars=100>"


def test_metrics_only_truncates_long_safe_strings() -> None:
    long_text = "s" * 100
    payload = {"status": long_text}
    result = redact_payload(payload, mode="metrics_only", max_text_chars=10)
    assert result["status"] == "s" * 10 + "…"


def test_redact_pii_false_skips_redaction_in_debug_redacted() -> None:
    payload = {"transcript": "keep me", "context": "x" * 50}
    result = redact_payload(
        payload,
        mode="debug_redacted",
        max_text_chars=10,
        redact_pii=False,
    )
    assert result == payload


class _CapturingSink:
    def __init__(self) -> None:
        self.run_attrs: list[dict] = []
        self.events: list[dict] = []
        self.spans: list[dict] = []
        self.metrics: list[dict] = []
        self.artifacts: list[tuple[str, str | bytes, str]] = []
        self.summaries: list[dict | None] = []

    def start_run(self, name: str, attrs: dict) -> str:
        self.run_attrs.append(attrs)
        return "run_test"

    def start_span(self, run_id: str, name: str, attrs: dict | None = None) -> str:
        self.spans.append({"phase": "start", "attrs": attrs or {}})
        return "span_test"

    def end_span(
        self,
        run_id: str,
        span_id: str,
        status: str = "ok",
        outputs: dict | None = None,
    ) -> None:
        self.spans.append({"phase": "end", "status": status, "outputs": outputs or {}})

    def log_event(self, run_id: str, name: str, payload: dict) -> None:
        self.events.append(payload)

    def log_metric(
        self,
        run_id: str,
        name: str,
        value: float,
        step: int | None = None,
    ) -> None:
        self.metrics.append({"name": name, "value": value, "step": step})

    def log_artifact(
        self,
        run_id: str,
        name: str,
        data: str | bytes,
        media_type: str = "application/json",
    ) -> None:
        self.artifacts.append((name, data, media_type))

    def end_run(
        self,
        run_id: str,
        status: str = "ok",
        summary: dict | None = None,
    ) -> None:
        self.summaries.append(summary)


def test_agent_trace_applies_redaction_consistently() -> None:
    sink = _CapturingSink()
    trace = AgentTrace(
        sink=sink,
        config=TraceConfig(mode="debug_redacted", max_text_chars=10),
    )
    run_id = trace.start_run("run", attrs={"prompt": "hidden prompt"})
    trace.log_event(run_id, "evt", payload={"transcript": "secret transcript"})
    with trace.span(run_id, "step", attrs={"context": "y" * 20}) as span:
        span.set_output({"completion": "model output"})
    trace.log_artifact(
        run_id,
        "report.json",
        json.dumps({"text": "artifact body"}),
    )
    trace.log_metric(run_id, "latency_sec", 0.9)
    trace.end_run(run_id, summary={"status": "ok", "raw_output": "final"})

    assert sink.run_attrs[0]["prompt"] == "<redacted:text chars=13>"
    assert sink.events[0]["transcript"] == "<redacted:text chars=17>"
    assert sink.spans[0]["attrs"]["context"] == "y" * 10 + "…"
    assert sink.spans[1]["outputs"]["completion"] == "<redacted:text chars=12>"

    artifact_data = sink.artifacts[0][1]
    assert isinstance(artifact_data, str)
    assert json.loads(artifact_data)["text"] == "<redacted:text chars=13>"

    assert sink.metrics[0]["value"] == 0.9
    assert sink.summaries[0]["status"] == "ok"
    assert sink.summaries[0]["raw_output"] == "<redacted:text chars=5>"


def test_agent_trace_metrics_only_preserves_safe_summary_fields(tmp_path: Path) -> None:
    sink = JsonlTraceSink(output_dir=tmp_path)
    trace = AgentTrace(sink=sink, config=TraceConfig(mode="metrics_only"))
    run_id = trace.start_run(
        "run",
        attrs={"model_id": "qwen3-8b", "prompt": "secret"},
    )
    trace.log_event(
        run_id,
        "done",
        payload={"segment_count": 2, "transcript": "hidden"},
    )
    trace.end_run(run_id, summary={"status": "ok", "validation_status": "passed"})

    records = [
        json.loads(line)
        for line in (tmp_path / run_id / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    run_start = next(r for r in records if r["event_type"] == "run_start")
    event = next(r for r in records if r["event_type"] == "event")
    run_end = next(r for r in records if r["event_type"] == "run_end")

    assert run_start["payload"]["attrs"]["model_id"] == "qwen3-8b"
    assert run_start["payload"]["attrs"]["prompt"] == "<redacted:text chars=6>"
    assert event["payload"]["segment_count"] == 2
    assert event["payload"]["transcript"] == "<redacted:text chars=6>"
    assert run_end["payload"]["summary"]["status"] == "ok"
    assert run_end["payload"]["summary"]["validation_status"] == "passed"
