"""MLflow trace sink — experiment-backed inspection for agent traces."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any
from uuid import uuid4

import mlflow

from src.mlflow_tracking import setup_mlflow_experiment
from src.observability.trace import utc_now_iso

DEFAULT_NER_EXPERIMENT = "audiototext-ner-agent"
_ARTIFACT_PREFIX = "artifacts"


class MlflowTraceSink:
    """Persists agent traces as MLflow runs, metrics, tags, and JSONL artifacts."""

    def __init__(
        self,
        experiment_name: str = DEFAULT_NER_EXPERIMENT,
        tracking_uri: str | None = None,
        artifact_root: Path | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.artifact_root = artifact_root
        self._trace_to_mlflow: dict[str, str] = {}
        self._run_events: dict[str, list[dict[str, Any]]] = {}
        self._event_counts: dict[str, int] = {}

    def start_run(self, name: str, attrs: dict[str, Any]) -> str:
        trace_run_id = f"run_{uuid4().hex}"
        setup_mlflow_experiment(
            self.experiment_name,
            tracking_uri=self.tracking_uri,
            artifact_root=self.artifact_root,
        )
        active_run = mlflow.start_run(run_name=name)
        mlflow_run_id = active_run.info.run_id

        self._trace_to_mlflow[trace_run_id] = mlflow_run_id
        self._run_events[trace_run_id] = []
        self._event_counts[trace_run_id] = 0

        mlflow.set_tag("trace_run_id", trace_run_id)
        mlflow.set_tag("mlflow_run_id", mlflow_run_id)
        mlflow.set_tag("trace_sink", "mlflow")
        self._log_attrs_as_params_and_tags(attrs)

        self._append_event(
            trace_run_id,
            event_type="run_start",
            name=name,
            payload={"attrs": attrs},
        )
        return trace_run_id

    def start_span(
        self,
        run_id: str,
        name: str,
        attrs: dict[str, Any] | None = None,
    ) -> str:
        span_id = f"span_{uuid4().hex}"
        self._append_event(
            run_id,
            event_type="span_start",
            name=name,
            span_id=span_id,
            payload={"attrs": attrs or {}},
        )
        return span_id

    def end_span(
        self,
        run_id: str,
        span_id: str,
        status: str = "ok",
        outputs: dict[str, Any] | None = None,
    ) -> None:
        self._append_event(
            run_id,
            event_type="span_end",
            span_id=span_id,
            status=status,
            payload={"outputs": outputs or {}},
        )

    def log_event(self, run_id: str, name: str, payload: dict[str, Any]) -> None:
        self._append_event(
            run_id,
            event_type="event",
            name=name,
            payload=payload,
        )
        self._log_event_count_metric(run_id)

    def log_metric(
        self,
        run_id: str,
        name: str,
        value: float,
        step: int | None = None,
    ) -> None:
        self._with_active_run(run_id, lambda: mlflow.log_metric(name, value, step=step))
        self._append_event(
            run_id,
            event_type="metric",
            name=name,
            payload={"value": value, "step": step},
        )

    def log_artifact(
        self,
        run_id: str,
        name: str,
        data: str | bytes,
        media_type: str = "application/json",
    ) -> None:
        artifact_path = f"{_ARTIFACT_PREFIX}/{name}"

        def _log() -> None:
            if isinstance(data, str):
                mlflow.log_text(data, artifact_file=artifact_path)
            else:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    local_path = Path(tmp_dir) / name
                    local_path.write_bytes(data)
                    mlflow.log_artifact(str(local_path), artifact_path=_ARTIFACT_PREFIX)

        self._with_active_run(run_id, _log)
        self._append_event(
            run_id,
            event_type="artifact",
            name=name,
            payload={"media_type": media_type, "path": artifact_path},
        )

    def end_run(
        self,
        run_id: str,
        status: str = "ok",
        summary: dict[str, Any] | None = None,
    ) -> None:
        summary = summary or {}
        self._append_event(
            run_id,
            event_type="run_end",
            status=status,
            payload={"summary": summary},
        )

        def _finalize() -> None:
            for key, value in summary.items():
                if isinstance(value, (str, int, float, bool)):
                    mlflow.set_tag(f"summary.{key}", str(value))

            mlflow.log_text(
                json.dumps(summary, ensure_ascii=False, indent=2),
                artifact_file="run_summary.json",
            )

            events = self._run_events.get(run_id, [])
            events_jsonl = "\n".join(
                json.dumps(record, ensure_ascii=False) for record in events
            )
            if events_jsonl:
                events_jsonl += "\n"
            mlflow.log_text(events_jsonl, artifact_file="trace_events.jsonl")

            mlflow.set_tag("trace_status", status)
            mlflow.end_run(status=_mlflow_run_status(status))

        try:
            self._with_active_run(run_id, _finalize)
        finally:
            self._run_events.pop(run_id, None)
            self._event_counts.pop(run_id, None)
            self._trace_to_mlflow.pop(run_id, None)

    def _append_event(
        self,
        run_id: str,
        *,
        event_type: str,
        name: str | None = None,
        span_id: str | None = None,
        status: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if run_id not in self._run_events:
            raise KeyError(f"Unknown run_id: {run_id}")

        record = {
            "timestamp": utc_now_iso(),
            "run_id": run_id,
            "mlflow_run_id": self._trace_to_mlflow.get(run_id),
            "event_type": event_type,
            "name": name,
            "span_id": span_id,
            "status": status,
            "payload": payload or {},
        }
        self._run_events[run_id].append(record)

    def _log_attrs_as_params_and_tags(self, attrs: dict[str, Any]) -> None:
        for key, value in attrs.items():
            if isinstance(value, (str, int, float, bool)):
                mlflow.log_param(key, value)
            else:
                mlflow.set_tag(key, json.dumps(value, ensure_ascii=False))

    def _log_event_count_metric(self, run_id: str) -> None:
        self._event_counts[run_id] = self._event_counts.get(run_id, 0) + 1
        count = float(self._event_counts[run_id])
        self._with_active_run(run_id, lambda: mlflow.log_metric("event_count", count))

    def _with_active_run(self, run_id: str, fn: Any) -> None:
        mlflow_run_id = self._trace_to_mlflow.get(run_id)
        if mlflow_run_id is None:
            raise KeyError(f"Unknown run_id: {run_id}")

        active = mlflow.active_run()
        if active is not None and active.info.run_id == mlflow_run_id:
            fn()
            return

        with mlflow.start_run(run_id=mlflow_run_id):
            fn()


def _mlflow_run_status(status: str) -> str:
    if status == "ok":
        return "FINISHED"
    if status in {"error", "failed"}:
        return "FAILED"
    return "FINISHED"
