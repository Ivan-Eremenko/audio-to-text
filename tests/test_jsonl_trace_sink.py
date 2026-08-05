"""Tests for JSONL trace sink."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.observability.sinks.jsonl import JsonlTraceSink
from src.observability.trace import AgentTrace, TraceConfig


def test_jsonl_trace_sink_run_and_span_lifecycle(tmp_path: Path) -> None:
    sink = JsonlTraceSink(output_dir=tmp_path)
    trace = AgentTrace(sink=sink, config=TraceConfig(mode="debug_full"))

    run_id = trace.start_run("fake_ner_run", attrs={"model_id": "qwen3-8b"})
    assert run_id.startswith("run_")

    with trace.span(run_id, "prepare_chunk", attrs={"chunk_id": "c1"}) as span:
        span.set_output({"segment_count": 3})

    trace.log_metric(run_id, "mention_recall", 0.42)
    trace.end_run(run_id, summary={"status": "ok"})

    trace_path = tmp_path / run_id / "trace.jsonl"
    assert trace_path.exists()

    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    event_types = [record["event_type"] for record in records]
    assert event_types == [
        "run_start",
        "span_start",
        "span_end",
        "metric",
        "run_end",
    ]
    assert all(record["run_id"] == run_id for record in records)

    span_start = next(record for record in records if record["event_type"] == "span_start")
    span_end = next(record for record in records if record["event_type"] == "span_end")
    assert span_start["span_id"].startswith("span_")
    assert span_start["span_id"] == span_end["span_id"]
    assert span_end["payload"]["outputs"] == {"segment_count": 3}


def test_jsonl_trace_sink_writes_artifact_file(tmp_path: Path) -> None:
    sink = JsonlTraceSink(output_dir=tmp_path)
    run_id = sink.start_run("artifact_run", attrs={})
    assert run_id.startswith("run_")

    sink.log_artifact(
        run_id,
        "validation_report.json",
        json.dumps({"valid": True}),
        media_type="application/json",
    )
    sink.end_run(run_id)

    artifact_path = tmp_path / run_id / "artifacts" / "validation_report.json"
    assert artifact_path.exists()
    assert json.loads(artifact_path.read_text(encoding="utf-8")) == {"valid": True}

    records = [
        json.loads(line)
        for line in (tmp_path / run_id / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    artifact_records = [record for record in records if record["event_type"] == "artifact"]
    assert len(artifact_records) == 1
    assert artifact_records[0]["payload"]["path"] == str(artifact_path)


def _event_payloads(tmp_path: Path, mode: str, *, redact_pii: bool = True) -> list[dict]:
    sink = JsonlTraceSink(output_dir=tmp_path)
    trace = AgentTrace(
        sink=sink,
        config=TraceConfig(mode=mode, max_text_chars=10, redact_pii=redact_pii),
    )
    long_text = "x" * 50
    run_id = trace.start_run("redaction_run", attrs={"prompt": long_text})
    trace.log_event(run_id, "chunk_ready", payload={"transcript": long_text})
    trace.end_run(run_id)

    records = [
        json.loads(line)
        for line in (tmp_path / run_id / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return [record["payload"] for record in records if record["event_type"] == "event"]


@pytest.mark.parametrize(
    ("mode", "expected_transcript"),
    [
        ("debug_full", "x" * 50),
        ("debug_redacted", "<redacted:text chars=50>"),
        ("metrics_only", "<redacted:text chars=50>"),
    ],
)
def test_trace_redaction_modes_for_events(
    tmp_path: Path,
    mode: str,
    expected_transcript: str | None,
) -> None:
    payloads = _event_payloads(tmp_path, mode)
    assert len(payloads) == 1
    assert payloads[0]["transcript"] == expected_transcript


def test_debug_full_skips_redaction_when_redact_pii_disabled(tmp_path: Path) -> None:
    payloads = _event_payloads(tmp_path, "debug_full", redact_pii=False)
    assert payloads[0]["transcript"] == "x" * 50


def test_trace_redaction_modes_for_span_attrs_and_outputs(tmp_path: Path) -> None:
    long_text = "y" * 50

    for mode, expected_context, expected_draft in [
        ("debug_full", long_text, long_text),
        ("debug_redacted", "y" * 10 + "…", "y" * 10 + "…"),
        (
            "metrics_only",
            "<redacted:text chars=50>",
            "<redacted:text chars=50>",
        ),
    ]:
        sink = JsonlTraceSink(output_dir=tmp_path / mode)
        trace = AgentTrace(
            sink=sink,
            config=TraceConfig(mode=mode, max_text_chars=10),
        )
        run_id = trace.start_run(f"run_{mode}", attrs={})
        with trace.span(run_id, "writer", attrs={"context": long_text}) as span:
            span.set_output({"draft": long_text})

        records = [
            json.loads(line)
            for line in (tmp_path / mode / run_id / "trace.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        span_start = next(r for r in records if r["event_type"] == "span_start")
        span_end = next(r for r in records if r["event_type"] == "span_end")

        assert span_start["payload"]["attrs"]["context"] == expected_context
        assert span_end["payload"]["outputs"]["draft"] == expected_draft
