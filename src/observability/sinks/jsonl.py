"""JSONL trace sink — local fallback for agent debugging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.observability.trace import utc_now_iso


class JsonlTraceSink:
    """Writes one JSONL file per run under ``artifacts/traces/<run_id>/``."""

    def __init__(self, output_dir: str | Path = "artifacts/traces") -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._run_files: dict[str, Path] = {}

    def start_run(self, name: str, attrs: dict[str, Any]) -> str:
        run_id = f"run_{uuid4().hex}"
        run_dir = self.output_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "artifacts").mkdir(exist_ok=True)
        trace_path = run_dir / "trace.jsonl"
        self._run_files[run_id] = trace_path
        self._write_record(
            run_id,
            event_type="run_start",
            name=name,
            payload={"attrs": attrs},
        )
        return run_id

    def start_span(
        self,
        run_id: str,
        name: str,
        attrs: dict[str, Any] | None = None,
    ) -> str:
        span_id = f"span_{uuid4().hex}"
        self._write_record(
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
        self._write_record(
            run_id,
            event_type="span_end",
            span_id=span_id,
            status=status,
            payload={"outputs": outputs or {}},
        )

    def log_event(self, run_id: str, name: str, payload: dict[str, Any]) -> None:
        self._write_record(
            run_id,
            event_type="event",
            name=name,
            payload=payload,
        )

    def log_metric(
        self,
        run_id: str,
        name: str,
        value: float,
        step: int | None = None,
    ) -> None:
        self._write_record(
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
        run_dir = self.output_dir / run_id / "artifacts"
        run_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = run_dir / name
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            artifact_path.write_bytes(data)
        else:
            artifact_path.write_text(data, encoding="utf-8")

        self._write_record(
            run_id,
            event_type="artifact",
            name=name,
            payload={
                "media_type": media_type,
                "path": str(artifact_path),
            },
        )

    def end_run(
        self,
        run_id: str,
        status: str = "ok",
        summary: dict[str, Any] | None = None,
    ) -> None:
        self._write_record(
            run_id,
            event_type="run_end",
            status=status,
            payload={"summary": summary or {}},
        )

    def _write_record(
        self,
        run_id: str,
        *,
        event_type: str,
        name: str | None = None,
        span_id: str | None = None,
        status: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> None:
        trace_path = self._run_files.get(run_id)
        if trace_path is None:
            raise KeyError(f"Unknown run_id: {run_id}")

        record = {
            "timestamp": utc_now_iso(),
            "run_id": run_id,
            "event_type": event_type,
            "name": name,
            "span_id": span_id,
            "status": status,
            "payload": payload or {},
        }
        with trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
