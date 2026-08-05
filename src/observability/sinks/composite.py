"""Composite trace sink — fan-out to multiple sinks (e.g. JSONL + MLflow)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from src.observability.trace import TraceSink


class CompositeTraceSink:
    """Calls every sink for each trace operation; returns the first sink's ids."""

    def __init__(self, sinks: Sequence[TraceSink]) -> None:
        if not sinks:
            raise ValueError("CompositeTraceSink requires at least one sink")
        self.sinks = list(sinks)
        self._run_ids: dict[str, list[str]] = {}
        self._span_ids: dict[str, list[str]] = {}

    def start_run(self, name: str, attrs: dict[str, Any]) -> str:
        run_ids = [sink.start_run(name, attrs) for sink in self.sinks]
        primary = run_ids[0]
        self._run_ids[primary] = run_ids
        return primary

    def start_span(
        self,
        run_id: str,
        name: str,
        attrs: dict[str, Any] | None = None,
    ) -> str:
        sink_run_ids = self._run_ids[run_id]
        span_ids = [
            sink.start_span(sink_run_id, name, attrs)
            for sink, sink_run_id in zip(self.sinks, sink_run_ids, strict=True)
        ]
        primary = span_ids[0]
        self._span_ids[primary] = span_ids
        return primary

    def end_span(
        self,
        run_id: str,
        span_id: str,
        status: str = "ok",
        outputs: dict[str, Any] | None = None,
    ) -> None:
        sink_run_ids = self._run_ids[run_id]
        sink_span_ids = self._span_ids[span_id]
        for sink, sink_run_id, sink_span_id in zip(
            self.sinks,
            sink_run_ids,
            sink_span_ids,
            strict=True,
        ):
            sink.end_span(sink_run_id, sink_span_id, status=status, outputs=outputs)

    def log_event(self, run_id: str, name: str, payload: dict[str, Any]) -> None:
        for sink, sink_run_id in zip(
            self.sinks,
            self._run_ids[run_id],
            strict=True,
        ):
            sink.log_event(sink_run_id, name, payload)

    def log_metric(
        self,
        run_id: str,
        name: str,
        value: float,
        step: int | None = None,
    ) -> None:
        for sink, sink_run_id in zip(
            self.sinks,
            self._run_ids[run_id],
            strict=True,
        ):
            sink.log_metric(sink_run_id, name, value, step=step)

    def log_artifact(
        self,
        run_id: str,
        name: str,
        data: str | bytes,
        media_type: str = "application/json",
    ) -> None:
        for sink, sink_run_id in zip(
            self.sinks,
            self._run_ids[run_id],
            strict=True,
        ):
            sink.log_artifact(sink_run_id, name, data, media_type=media_type)

    def end_run(
        self,
        run_id: str,
        status: str = "ok",
        summary: dict[str, Any] | None = None,
    ) -> None:
        for sink, sink_run_id in zip(
            self.sinks,
            self._run_ids[run_id],
            strict=True,
        ):
            sink.end_run(sink_run_id, status=status, summary=summary)
        self._run_ids.pop(run_id, None)
