"""Meeting-level orchestrator: export → LM Studio chunks → validate → apply."""

from __future__ import annotations

import time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from apps.analysis.entity_summary_apply import (
    ApplyEntitySummaryResult,
    apply_entity_summaries,
)
from apps.analysis.entity_summary_export import (
    DEFAULT_CHUNK_SIZE,
    export_meeting_entity_summaries,
    normalize_entity_summary_categories,
)
from apps.analysis.entity_summary_report import (
    build_entity_summary_ui_report,
    with_live_entity_summary_items,
)
from apps.analysis.entity_summary_validate import (
    ValidatedEntitySummaryResult,
    validate_entity_summary_response,
)
from apps.analysis.services import get_or_create_analysis_state
from apps.meetings.formatting import format_duration_label
from src.contracts.entity_summary import (
    EntitySummaryBatch,
    EntitySummaryInputItem,
    EntitySummaryOutputItem,
)
from src.llm.entity_summary import resolve_entity_summary_model, summarize_entity_batch
from src.llm.providers.base import LLMProvider
from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider

ProgressCallback = Callable[..., None]


@dataclass
class MeetingEntitySummaryRunResult:
    ok: bool
    dry_run: bool
    triple_count: int = 0
    chunk_count: int = 0
    model_id: str = ""
    error: str = ""
    issues: list[str] = field(default_factory=list)
    apply: ApplyEntitySummaryResult | None = None
    response_items: list[EntitySummaryOutputItem] = field(default_factory=list)
    ui_report: dict[str, Any] | None = None
    duration_sec: float | None = None
    duration_label: str = ""

    @property
    def created(self) -> int:
        return self.apply.created if self.apply else 0


def _serialize_request_chunk(items: list[EntitySummaryInputItem]) -> dict[str, Any]:
    return {"items": [item.model_dump(mode="json") for item in items]}


def _serialize_response_batch(batch: EntitySummaryBatch) -> dict[str, Any]:
    return batch.model_dump(mode="json")


def _write_audit(meeting, payload: dict[str, Any]) -> None:
    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {})}
    metadata["entity_summary"] = payload
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])


def run_meeting_entity_summaries(
    meeting,
    *,
    apply: bool = False,
    dry_run: bool | None = None,
    include_unreviewed: bool = False,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    categories: Collection[str] | None = None,
    provider: LLMProvider | None = None,
    model: str | None = None,
    on_progress: ProgressCallback | None = None,
) -> MeetingEntitySummaryRunResult:
    """
    Full meeting EntitySummary pipeline.

    Safe default: dry_run (no EntitySummary writes). Pass apply=True to write.
    Chunks are sequential; apply runs once after all chunks validate.
    Any chunk API/parse/validate failure → fail-closed, no DB writes.
    Does not create or modify MeetingSummary (ADR-009).

    ``categories=None`` uses the product default category set.
    """
    if dry_run is None:
        dry_run = not apply
    else:
        dry_run = bool(dry_run)
        apply = not dry_run

    resolved_categories = normalize_entity_summary_categories(categories)
    export = export_meeting_entity_summaries(
        meeting,
        include_unreviewed=include_unreviewed,
        chunk_size=chunk_size,
        categories=resolved_categories,
    )
    result = MeetingEntitySummaryRunResult(
        ok=True,
        dry_run=dry_run,
        triple_count=export.triple_count,
        chunk_count=len(export.chunks),
    )

    start_time = time.perf_counter()

    def _finish_timing(audit_dict: dict[str, Any]) -> tuple[float, str]:
        dur_sec = round(time.perf_counter() - start_time, 3)
        dur_lbl = format_duration_label(dur_sec)
        result.duration_sec = dur_sec
        result.duration_label = dur_lbl
        audit_dict["duration_sec"] = dur_sec
        audit_dict["duration_label"] = dur_lbl
        return dur_sec, dur_lbl

    if on_progress is not None:
        on_progress(
            chunks_processed=0,
            chunks_total=len(export.chunks),
            triples_total=export.triple_count,
        )

    model_id = ""
    try:
        if model and str(model).strip():
            model_id = str(model).strip()
        elif isinstance(provider, OpenAICompatibleProvider) or provider is None:
            model_id = resolve_entity_summary_model(
                model=None,
                provider=provider if isinstance(provider, OpenAICompatibleProvider) else None,
            )
        else:
            model_id = (model or "").strip() or "injected"
    except Exception as exc:  # noqa: BLE001 — surface model resolution failures
        if export.triple_count > 0:
            result.ok = False
            result.error = f"model resolution failed: {exc}"
            audit_fail = {
                "ran_at": datetime.now(timezone.utc).isoformat(),
                "dry_run": dry_run,
                "triple_count": export.triple_count,
                "chunk_count": len(export.chunks),
                "include_unreviewed": include_unreviewed,
                "categories": list(resolved_categories),
                "status": "failed",
                "error": result.error,
            }
            _finish_timing(audit_fail)
            _write_audit(meeting, audit_fail)
            return result
        model_id = ""

    result.model_id = model_id

    audit: dict[str, Any] = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "triple_count": export.triple_count,
        "chunk_count": len(export.chunks),
        "include_unreviewed": include_unreviewed,
        "categories": list(resolved_categories),
        "model_id": model_id,
        "request_chunks": [],
        "response_chunks": [],
        "status": "ok",
    }

    if export.triple_count == 0:
        result.ok = False
        result.error = "no triples for selected categories"
        audit["status"] = "empty"
        audit["error"] = result.error
        dur_sec, dur_lbl = _finish_timing(audit)
        empty_report = build_entity_summary_ui_report(
            response_items=[],
            apply=ApplyEntitySummaryResult(
                dry_run=dry_run,
                categories=list(resolved_categories),
            ),
            triple_count=0,
            model_id=model_id,
            ran_at=audit["ran_at"],
            duration_sec=dur_sec,
            duration_label=dur_lbl,
        )
        audit["ui_report"] = empty_report
        result.ui_report = empty_report
        _write_audit(meeting, audit)
        result.apply = ApplyEntitySummaryResult(
            dry_run=dry_run,
            categories=list(resolved_categories),
        )
        return result

    validated_items: list[EntitySummaryOutputItem] = []

    for index, request_chunk in enumerate(export.chunks):
        audit["request_chunks"].append(_serialize_request_chunk(request_chunk))
        try:
            response_batch, _completions = summarize_entity_batch(
                request_chunk,
                provider=provider,
                model=model_id,
            )
        except Exception as exc:  # noqa: BLE001 — fail-closed for any client/SO error
            result.ok = False
            result.error = f"chunk {index}: {exc}"
            audit["status"] = "failed"
            audit["error"] = result.error
            _finish_timing(audit)
            _write_audit(meeting, audit)
            return result

        audit["response_chunks"].append(_serialize_response_batch(response_batch))
        validated: ValidatedEntitySummaryResult = validate_entity_summary_response(
            request_chunk,
            response_batch.items,
        )
        if not validated.ok:
            result.ok = False
            result.issues = [
                f"{issue.code}: {issue.message}" for issue in validated.issues
            ]
            result.error = f"chunk {index}: validation failed"
            audit["status"] = "validation_failed"
            audit["issues"] = result.issues
            _finish_timing(audit)
            _write_audit(meeting, audit)
            return result

        validated_items.extend(validated.items)
        if on_progress is not None:
            on_progress(
                chunks_processed=index + 1,
                chunks_total=len(export.chunks),
                triples_total=export.triple_count,
            )

    result.response_items = validated_items
    apply_result = apply_entity_summaries(
        meeting,
        validated_items,
        export.items_by_group_id,
        dry_run=dry_run,
        model_id=model_id,
        categories=resolved_categories,
    )
    result.apply = apply_result
    audit["apply"] = {
        "created": apply_result.created,
        "dry_run": apply_result.dry_run,
        "group_ids": apply_result.group_ids,
    }
    dur_sec, dur_lbl = _finish_timing(audit)
    ui_report = build_entity_summary_ui_report(
        response_items=validated_items,
        apply=apply_result,
        triple_count=export.triple_count,
        model_id=model_id,
        ran_at=audit["ran_at"],
        duration_sec=dur_sec,
        duration_label=dur_lbl,
    )
    if not dry_run:
        ui_report = with_live_entity_summary_items(meeting, ui_report) or ui_report
    audit["ui_report"] = ui_report
    result.ui_report = ui_report
    _write_audit(meeting, audit)
    return result
