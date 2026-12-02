"""CLI for sample-driven fake NER run with tracing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Literal

from src.datasets.sample_loader import load_sample
from src.ner.fake_writer import build_fake_chunk_result
from src.ner.sample_segments import select_non_empty_segments
from src.ner.validation import validate_chunk_extraction
from src.observability.sinks.composite import CompositeTraceSink

from src.observability.sinks.jsonl import JsonlTraceSink
from src.observability.sinks.mlflow import DEFAULT_NER_EXPERIMENT, MlflowTraceSink
from src.observability.trace import AgentTrace, TraceConfig, TraceSink

TraceMode = Literal["debug_full", "debug_redacted", "metrics_only"]
TraceSinkChoice = Literal["jsonl", "mlflow", "both"]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run deterministic fake NER on a transcript sample with tracing.",
    )
    parser.add_argument(
        "--sample",
        required=True,
        help="Sample id from datasets/samples/manifest.json (e.g. purchase_meeting)",
    )
    parser.add_argument(
        "--samples-dir",
        default="datasets/samples",
        help="Directory containing manifest and sample JSON files",
    )
    parser.add_argument(
        "--trace-mode",
        choices=["debug_full", "debug_redacted", "metrics_only"],
        default="debug_redacted",
        help="Trace redaction mode",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=3,
        help="Maximum number of non-empty segments to process",
    )
    parser.add_argument(
        "--artifacts-dir",
        default="artifacts/traces",
        help="Base directory for JSONL traces and artifacts",
    )
    parser.add_argument(
        "--trace-sink",
        choices=["jsonl", "mlflow", "both"],
        default="jsonl",
        help="Trace sink backend (default: jsonl)",
    )
    parser.add_argument(
        "--mlflow-experiment",
        default=DEFAULT_NER_EXPERIMENT,
        help="MLflow experiment name when using mlflow or both trace sink",
    )
    return parser.parse_args(argv)


def _build_trace_sink(
    *,
    trace_sink: TraceSinkChoice,
    artifacts_dir: Path | str,
    mlflow_experiment: str,
    mlflow_tracking_uri: str | None = None,
    mlflow_artifact_root: Path | None = None,
) -> TraceSink:
    if trace_sink == "jsonl":
        return JsonlTraceSink(output_dir=artifacts_dir)
    if trace_sink == "mlflow":
        return MlflowTraceSink(
            experiment_name=mlflow_experiment,
            tracking_uri=mlflow_tracking_uri,
            artifact_root=mlflow_artifact_root,
        )
    return CompositeTraceSink(
        [
            JsonlTraceSink(output_dir=artifacts_dir),
            MlflowTraceSink(
                experiment_name=mlflow_experiment,
                tracking_uri=mlflow_tracking_uri,
                artifact_root=mlflow_artifact_root,
            ),
        ]
    )


def run_fake_ner(
    *,
    sample_id: str,
    samples_dir: Path | str = "datasets/samples",
    trace_mode: TraceMode = "debug_redacted",
    limit: int = 3,
    artifacts_dir: Path | str = "artifacts/traces",
    trace_sink: TraceSinkChoice = "jsonl",
    mlflow_experiment: str = DEFAULT_NER_EXPERIMENT,
    mlflow_tracking_uri: str | None = None,
    mlflow_artifact_root: Path | None = None,
) -> str:
    """Execute fake NER run; return trace run_id."""
    sink = _build_trace_sink(
        trace_sink=trace_sink,
        artifacts_dir=artifacts_dir,
        mlflow_experiment=mlflow_experiment,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_artifact_root=mlflow_artifact_root,
    )
    trace = AgentTrace(
        sink=sink,
        config=TraceConfig(mode=trace_mode),
    )

    run_id = trace.start_run(
        "fake_ner_run",
        attrs={
            "sample_id": sample_id,
            "trace_mode": trace_mode,
            "trace_sink": trace_sink,
            "agent_version": "fake-v0",
            "schema_version": "entities-v0",
        },
    )

    with trace.span(run_id, "prepare_sample") as span:
        loaded = load_sample(sample_id, samples_dir=samples_dir)
        span.set_output(
            {
                "transcript_id": loaded.transcript.transcript_id,
                "segment_count": len(loaded.transcript.segments),
                "language": loaded.metadata.language,
            }
        )

    with trace.span(run_id, "select_segments", attrs={"limit": limit}) as span:
        selected = select_non_empty_segments(loaded.transcript, limit=limit)
        span.set_output(
            {
                "selected_segment_count": len(selected),
                "segment_ids": [segment.segment_id for segment in selected],
            }
        )

    chunk_id = f"{loaded.transcript.transcript_id}_chunk_0"

    with trace.span(run_id, "fake_writer_output", attrs={"chunk_id": chunk_id}) as span:
        chunk_result = build_fake_chunk_result(chunk_id=chunk_id, segments=selected)
        span.set_output(
            {
                "entity_candidate_count": len(chunk_result.entities),
                "transcript_segment_ids": chunk_result.transcript_segment_ids,
            }
        )

    with trace.span(run_id, "validate_entities") as span:
        validation = validate_chunk_extraction(
            chunk_result,
            transcript=loaded.transcript,
        )
        span.set_output(
            {
                "validation_valid": validation.valid,
                "validation_issue_count": len(validation.issues),
            }
        )

    trace.log_metric(run_id, "selected_segment_count", float(len(selected)))
    trace.log_metric(run_id, "entity_candidate_count", float(len(chunk_result.entities)))
    trace.log_metric(run_id, "validation_issue_count", float(len(validation.issues)))

    trace.log_artifact(
        run_id,
        "chunk_extraction_result.json",
        chunk_result.model_dump_json(indent=2),
    )
    trace.log_artifact(
        run_id,
        "validation_report.json",
        validation.model_dump_json(indent=2),
    )
    trace.log_artifact(
        run_id,
        "selected_segments.json",
        json.dumps(
            [segment.model_dump() for segment in selected],
            ensure_ascii=False,
            indent=2,
        ),
    )

    trace.end_run(
        run_id,
        summary={
            "sample_id": sample_id,
            "transcript_id": loaded.transcript.transcript_id,
            "selected_segment_count": len(selected),
            "entity_candidate_count": len(chunk_result.entities),
            "validation_valid": validation.valid,
            "validation_issue_count": len(validation.issues),
        },
    )
    return run_id


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    run_id = run_fake_ner(
        sample_id=args.sample,
        samples_dir=args.samples_dir,
        trace_mode=args.trace_mode,
        limit=args.limit,
        artifacts_dir=args.artifacts_dir,
        trace_sink=args.trace_sink,
        mlflow_experiment=args.mlflow_experiment,
    )
    print(f"fake_ner_run complete: {run_id}")


if __name__ == "__main__":
    main()
