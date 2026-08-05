"""Tests for MLflow trace sink."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("yaml")
pytestmark = pytest.mark.ml

from mlflow.tracking import MlflowClient

from src.observability.sinks.mlflow import MlflowTraceSink


@pytest.fixture
def mlflow_env(tmp_path: Path) -> tuple[str, Path]:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    return tracking_uri, artifact_root


def _read_logged_text(client: MlflowClient, run_id: str, artifact_path: str) -> str:
    local_dir = client.download_artifacts(run_id, artifact_path)
    return Path(local_dir).read_text(encoding="utf-8")


def test_mlflow_trace_sink_run_lifecycle(mlflow_env: tuple[str, Path]) -> None:
    tracking_uri, artifact_root = mlflow_env
    sink = MlflowTraceSink(
        experiment_name="test-ner-agent",
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
    )

    run_id = sink.start_run(
        "test_run",
        attrs={"sample_id": "demo", "trace_mode": "debug_redacted"},
    )
    assert run_id.startswith("run_")

    span_id = sink.start_span(run_id, "prepare", attrs={"limit": 3})
    sink.end_span(run_id, span_id, outputs={"segment_count": 2})
    sink.log_event(run_id, "checkpoint", {"step": 1})
    sink.log_metric(run_id, "entity_candidate_count", 4.0)
    sink.log_artifact(
        run_id,
        "chunk_extraction_result.json",
        json.dumps({"entities": []}, indent=2),
    )
    sink.end_run(
        run_id,
        summary={
            "sample_id": "demo",
            "entity_candidate_count": 4,
            "validation_valid": True,
        },
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    mlflow_run_id = client.search_runs(
        experiment_ids=[
            client.get_experiment_by_name("test-ner-agent").experiment_id
        ],
        max_results=1,
    )[0].info.run_id
    run = client.get_run(mlflow_run_id)

    assert run.data.params["sample_id"] == "demo"
    assert run.data.params["trace_mode"] == "debug_redacted"
    assert run.data.tags["trace_run_id"] == run_id
    assert run.data.tags["trace_sink"] == "mlflow"
    assert run.data.tags["summary.sample_id"] == "demo"
    assert run.data.tags["summary.validation_valid"] == "True"
    assert run.data.metrics["entity_candidate_count"] == 4.0

    summary = json.loads(_read_logged_text(client, mlflow_run_id, "run_summary.json"))
    assert summary["entity_candidate_count"] == 4

    events_text = _read_logged_text(client, mlflow_run_id, "trace_events.jsonl")
    events = [json.loads(line) for line in events_text.splitlines() if line.strip()]
    event_types = [event["event_type"] for event in events]
    assert "run_start" in event_types
    assert "span_start" in event_types
    assert "span_end" in event_types
    assert "event" in event_types
    assert "metric" in event_types
    assert "artifact" in event_types
    assert "run_end" in event_types

    artifact_text = _read_logged_text(
        client,
        mlflow_run_id,
        "artifacts/chunk_extraction_result.json",
    )
    assert json.loads(artifact_text) == {"entities": []}


def test_mlflow_trace_sink_logs_bytes_artifact(mlflow_env: tuple[str, Path]) -> None:
    tracking_uri, artifact_root = mlflow_env
    sink = MlflowTraceSink(
        experiment_name="test-ner-bytes",
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
    )

    run_id = sink.start_run("bytes_run", attrs={"sample_id": "demo"})
    sink.log_artifact(run_id, "payload.bin", b"binary-payload", media_type="application/octet-stream")
    sink.end_run(run_id, summary={"sample_id": "demo"})

    client = MlflowClient(tracking_uri=tracking_uri)
    mlflow_run_id = client.search_runs(
        experiment_ids=[client.get_experiment_by_name("test-ner-bytes").experiment_id],
        max_results=1,
    )[0].info.run_id
    local_dir = client.download_artifacts(mlflow_run_id, "artifacts/payload.bin")
    assert Path(local_dir).read_bytes() == b"binary-payload"


def test_mlflow_trace_sink_end_run_after_error_is_safe(mlflow_env: tuple[str, Path]) -> None:
    tracking_uri, artifact_root = mlflow_env
    sink = MlflowTraceSink(
        experiment_name="test-ner-error",
        tracking_uri=tracking_uri,
        artifact_root=artifact_root,
    )

    run_id = sink.start_run("error_run", attrs={"sample_id": "demo"})
    span_id = sink.start_span(run_id, "failing_step")
    sink.end_span(run_id, span_id, status="error", outputs={"error": "boom"})
    sink.end_run(run_id, status="error", summary={"sample_id": "demo"})

    client = MlflowClient(tracking_uri=tracking_uri)
    mlflow_run_id = client.search_runs(
        experiment_ids=[client.get_experiment_by_name("test-ner-error").experiment_id],
        max_results=1,
    )[0].info.run_id
    run = client.get_run(mlflow_run_id)
    assert run.info.status == "FAILED"
    assert run.data.tags["trace_status"] == "error"

    events_text = _read_logged_text(client, mlflow_run_id, "trace_events.jsonl")
    assert "run_end" in events_text

    with pytest.raises(KeyError):
        sink.log_metric(run_id, "late_metric", 1.0)
