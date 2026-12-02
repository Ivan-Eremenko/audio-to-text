"""Tests for fake NER run plumbing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mlflow")
pytest.importorskip("yaml")
pytestmark = pytest.mark.ml

from mlflow.tracking import MlflowClient

from src.contracts.transcript import MeetingTranscript, TranscriptSegment
from src.ner.fake_ner_run import run_fake_ner
from src.ner.fake_writer import build_fake_chunk_result
from src.ner.sample_segments import select_non_empty_segments
from src.ner.validation import validate_chunk_extraction

SAMPLES_DIR_PATH = Path("datasets/samples")


def _minimal_transcript() -> MeetingTranscript:
    return MeetingTranscript(
        transcript_id="demo",
        duration_sec=30.0,
        segments=[
            TranscriptSegment(
                segment_id="0",
                text="Нужно обновить систему документооборота",
                start_time=0.0,
                end_time=5.0,
                speaker_label="Speaker_1",
            ),
            TranscriptSegment(
                segment_id="1",
                text="   ",
                start_time=5.0,
                end_time=6.0,
            ),
            TranscriptSegment(
                segment_id="2",
                text="Краткий отчёт готов",
                start_time=6.0,
                end_time=10.0,
                speaker_label="Speaker_2",
            ),
        ],
    )


def test_select_non_empty_segments_skips_empty() -> None:
    transcript = _minimal_transcript()
    selected = select_non_empty_segments(transcript, limit=3)
    assert len(selected) == 2
    assert all(segment.text.strip() for segment in selected)


def test_build_fake_chunk_result_is_valid() -> None:
    transcript = _minimal_transcript()
    selected = select_non_empty_segments(transcript, limit=2)
    result = build_fake_chunk_result(chunk_id="chunk-0", segments=selected)
    assert result.chunk_id == "chunk-0"
    assert len(result.entities) == len(selected)
    assert result.entities[0].mention_text


def test_validate_chunk_extraction_passes_for_fake_result() -> None:
    transcript = _minimal_transcript()
    selected = select_non_empty_segments(transcript, limit=2)
    result = build_fake_chunk_result(chunk_id="chunk-0", segments=selected)
    report = validate_chunk_extraction(result, transcript=transcript)
    assert report.valid is True
    assert report.issues == []


def test_fake_run_writes_trace_and_artifacts(tmp_path: Path) -> None:
    sample_path = SAMPLES_DIR_PATH / "Purchase_meeting.json"
    if not sample_path.exists():
        pytest.skip(f"Sample not found: {sample_path}")

    run_id = run_fake_ner(
        sample_id="purchase_meeting",
        samples_dir=SAMPLES_DIR_PATH,
        trace_mode="debug_redacted",
        limit=3,
        artifacts_dir=tmp_path,
    )

    trace_path = tmp_path / run_id / "trace.jsonl"
    assert trace_path.exists()

    records = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    event_types = [record["event_type"] for record in records]
    assert "run_start" in event_types
    assert "run_end" in event_types
    assert event_types.count("span_start") == 4
    assert event_types.count("span_end") == 4
    assert event_types.count("artifact") == 3

    span_names = [
        record["name"]
        for record in records
        if record["event_type"] == "span_start"
    ]
    assert span_names == [
        "prepare_sample",
        "select_segments",
        "fake_writer_output",
        "validate_entities",
    ]

    artifacts_dir = tmp_path / run_id / "artifacts"
    assert (artifacts_dir / "chunk_extraction_result.json").exists()
    assert (artifacts_dir / "validation_report.json").exists()
    assert (artifacts_dir / "selected_segments.json").exists()

    chunk_payload = json.loads(
        (artifacts_dir / "chunk_extraction_result.json").read_text(encoding="utf-8")
    )
    assert chunk_payload["entities"]


def test_metrics_only_redacts_sensitive_artifact_fields(tmp_path: Path) -> None:
    sample_path = SAMPLES_DIR_PATH / "Purchase_meeting.json"
    if not sample_path.exists():
        pytest.skip(f"Sample not found: {sample_path}")

    run_id = run_fake_ner(
        sample_id="purchase_meeting",
        samples_dir=SAMPLES_DIR_PATH,
        trace_mode="metrics_only",
        limit=1,
        artifacts_dir=tmp_path,
    )

    selected_path = tmp_path / run_id / "artifacts" / "selected_segments.json"
    payload = json.loads(selected_path.read_text(encoding="utf-8"))
    assert payload
    assert payload[0]["text"].startswith("<redacted:text chars=")

    chunk_path = tmp_path / run_id / "artifacts" / "chunk_extraction_result.json"
    chunk_payload = json.loads(chunk_path.read_text(encoding="utf-8"))
    assert chunk_payload["entities"][0]["mention_text"].startswith("<redacted:text chars=")


@pytest.fixture
def mlflow_test_env(tmp_path: Path) -> tuple[str, Path]:
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = tmp_path / "mlflow_artifacts"
    artifact_root.mkdir()
    return tracking_uri, artifact_root


def test_fake_run_jsonl_sink_default(tmp_path: Path) -> None:
    sample_path = SAMPLES_DIR_PATH / "Purchase_meeting.json"
    if not sample_path.exists():
        pytest.skip(f"Sample not found: {sample_path}")

    run_id = run_fake_ner(
        sample_id="purchase_meeting",
        samples_dir=SAMPLES_DIR_PATH,
        trace_mode="debug_redacted",
        limit=3,
        artifacts_dir=tmp_path,
        trace_sink="jsonl",
    )

    assert (tmp_path / run_id / "trace.jsonl").exists()


def test_fake_run_mlflow_sink(tmp_path: Path, mlflow_test_env: tuple[str, Path]) -> None:
    sample_path = SAMPLES_DIR_PATH / "Purchase_meeting.json"
    if not sample_path.exists():
        pytest.skip(f"Sample not found: {sample_path}")

    tracking_uri, artifact_root = mlflow_test_env
    run_id = run_fake_ner(
        sample_id="purchase_meeting",
        samples_dir=SAMPLES_DIR_PATH,
        trace_mode="debug_redacted",
        limit=3,
        artifacts_dir=tmp_path,
        trace_sink="mlflow",
        mlflow_experiment="test-fake-ner-mlflow",
        mlflow_tracking_uri=tracking_uri,
        mlflow_artifact_root=artifact_root,
    )

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("test-fake-ner-mlflow")
    assert experiment is not None

    runs = client.search_runs(experiment_ids=[experiment.experiment_id], max_results=1)
    assert runs
    mlflow_run = runs[0]
    assert mlflow_run.data.params["sample_id"] == "purchase_meeting"
    assert mlflow_run.data.params["trace_sink"] == "mlflow"
    assert mlflow_run.data.tags["trace_run_id"] == run_id
    assert "selected_segment_count" in mlflow_run.data.metrics
    assert "entity_candidate_count" in mlflow_run.data.metrics
    assert "validation_issue_count" in mlflow_run.data.metrics

    summary_path = client.download_artifacts(mlflow_run.info.run_id, "run_summary.json")
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    assert summary["sample_id"] == "purchase_meeting"

    events_path = client.download_artifacts(mlflow_run.info.run_id, "trace_events.jsonl")
    events = [
        json.loads(line)
        for line in Path(events_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(event["event_type"] == "run_end" for event in events)


def test_fake_run_both_sinks(tmp_path: Path, mlflow_test_env: tuple[str, Path]) -> None:
    sample_path = SAMPLES_DIR_PATH / "Purchase_meeting.json"
    if not sample_path.exists():
        pytest.skip(f"Sample not found: {sample_path}")

    tracking_uri, artifact_root = mlflow_test_env
    run_id = run_fake_ner(
        sample_id="purchase_meeting",
        samples_dir=SAMPLES_DIR_PATH,
        trace_mode="debug_redacted",
        limit=2,
        artifacts_dir=tmp_path,
        trace_sink="both",
        mlflow_experiment="test-fake-ner-both",
        mlflow_tracking_uri=tracking_uri,
        mlflow_artifact_root=artifact_root,
    )

    trace_path = tmp_path / run_id / "trace.jsonl"
    assert trace_path.exists()

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("test-fake-ner-both")
    assert experiment is not None
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="params.sample_id = 'purchase_meeting'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    assert runs
    assert runs[0].data.params["trace_sink"] == "both"
    assert runs[0].data.tags["trace_run_id"].startswith("run_")
