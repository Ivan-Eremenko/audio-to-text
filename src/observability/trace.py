"""Minimal agent tracing API (MLflow-first later, JSONL fallback now)."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from typing import Any, Iterator, Literal, Protocol

from pydantic import BaseModel

from src.observability.redaction import redact_payload


class TraceConfig(BaseModel):
    """Controls how much text and prompt detail is persisted in traces."""

    mode: Literal["debug_full", "debug_redacted", "metrics_only"] = "debug_redacted"
    max_text_chars: int = 2000
    redact_pii: bool = True
    log_raw_prompts: bool = False


class TraceSink(Protocol):
    """Sink interface compatible with future MLflow/OpenTelemetry adapters."""

    def start_run(self, name: str, attrs: dict[str, Any]) -> str: ...

    def start_span(
        self,
        run_id: str,
        name: str,
        attrs: dict[str, Any] | None = None,
    ) -> str: ...

    def end_span(
        self,
        run_id: str,
        span_id: str,
        status: str = "ok",
        outputs: dict[str, Any] | None = None,
    ) -> None: ...

    def log_event(self, run_id: str, name: str, payload: dict[str, Any]) -> None: ...

    def log_metric(
        self,
        run_id: str,
        name: str,
        value: float,
        step: int | None = None,
    ) -> None: ...

    def log_artifact(
        self,
        run_id: str,
        name: str,
        data: str | bytes,
        media_type: str = "application/json",
    ) -> None: ...

    def end_run(
        self,
        run_id: str,
        status: str = "ok",
        summary: dict[str, Any] | None = None,
    ) -> None: ...


class _SpanContext:
    def __init__(self) -> None:
        self.outputs: dict[str, Any] = {}

    def set_output(self, outputs: dict[str, Any]) -> None:
        self.outputs = outputs


class AgentTrace:
    """Thin wrapper around a TraceSink with span context managers."""

    def __init__(
        self,
        sink: TraceSink,
        config: TraceConfig | None = None,
    ) -> None:
        self.sink = sink
        self.config = config or TraceConfig()
        self._active_run_id: str | None = None

    def start_run(self, name: str, attrs: dict[str, Any] | None = None) -> str:
        run_id = self.sink.start_run(name, self._maybe_redact(attrs or {}))
        self._active_run_id = run_id
        return run_id

    def end_run(
        self,
        run_id: str | None = None,
        status: str = "ok",
        summary: dict[str, Any] | None = None,
    ) -> None:
        target_run_id = run_id or self._active_run_id
        if target_run_id is None:
            raise ValueError("No active run_id to end")
        self.sink.end_run(
            target_run_id,
            status=status,
            summary=self._maybe_redact(summary) if summary is not None else None,
        )
        if target_run_id == self._active_run_id:
            self._active_run_id = None

    def log_event(self, run_id: str, name: str, payload: dict[str, Any]) -> None:
        self.sink.log_event(run_id, name, self._maybe_redact(payload))

    def log_metric(
        self,
        run_id: str,
        name: str,
        value: float,
        step: int | None = None,
    ) -> None:
        self.sink.log_metric(run_id, name, value, step=step)

    def log_artifact(
        self,
        run_id: str,
        name: str,
        data: str | bytes,
        media_type: str = "application/json",
    ) -> None:
        redacted_data = self._maybe_redact_artifact(data, media_type=media_type)
        self.sink.log_artifact(run_id, name, redacted_data, media_type=media_type)

    @contextmanager
    def span(
        self,
        run_id: str,
        name: str,
        attrs: dict[str, Any] | None = None,
    ) -> Iterator[_SpanContext]:
        span_id = self.sink.start_span(run_id, name, self._maybe_redact(attrs or {}))
        context = _SpanContext()
        context.outputs = {}
        try:
            yield context
        except Exception as exc:
            self.sink.end_span(
                run_id,
                span_id,
                status="error",
                outputs=self._maybe_redact({"error": str(exc)}),
            )
            raise
        else:
            self.sink.end_span(
                run_id,
                span_id,
                status="ok",
                outputs=self._maybe_redact(context.outputs),
            )

    def _maybe_redact(self, payload: dict[str, Any] | None) -> dict[str, Any]:
        if payload is None:
            return {}
        redacted = redact_payload(
            payload,
            mode=self.config.mode,
            max_text_chars=self.config.max_text_chars,
            redact_pii=self.config.redact_pii,
        )
        if isinstance(redacted, dict):
            return redacted
        return {"value": redacted}

    def _maybe_redact_artifact(
        self,
        data: str | bytes,
        *,
        media_type: str,
    ) -> str | bytes:
        if self.config.mode == "debug_full" or not self.config.redact_pii:
            return data
        if isinstance(data, bytes):
            return data

        if media_type == "application/json":
            try:
                parsed = json.loads(data)
            except json.JSONDecodeError:
                parsed = data
        else:
            parsed = data

        redacted = redact_payload(
            parsed,
            mode=self.config.mode,
            max_text_chars=self.config.max_text_chars,
            redact_pii=self.config.redact_pii,
        )
        if isinstance(redacted, str):
            return redacted
        return json.dumps(redacted, ensure_ascii=False)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
