"""Meeting-level orchestrator: export → map → reduce → validate → apply → embed."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from apps.analysis.meeting_context_apply import (
    ApplyMeetingContextResult,
    apply_meeting_context,
    current_meeting_summary,
    hashes_match_current,
)
from apps.analysis.meeting_context_embed import embed_meeting_summary
from apps.analysis.meeting_context_export import export_meeting_context
from apps.analysis.meeting_context_validate import (
    validate_meeting_context_chunk,
    validate_meeting_context_document,
)
from apps.analysis.services import get_or_create_analysis_state
from apps.meetings.formatting import format_duration_label
from src.contracts.meeting_context import (
    CHUNK_MAX_CHARS,
    CHUNK_MAX_TURNS,
    MEETING_CONTEXT_PIPELINE_VERSION,
    MeetingContextChunk,
    MeetingContextDocument,
)
from src.embeddings.cohort import load_meeting_context_embedding_cohort
from src.embeddings.provider import EmbeddingProvider
from src.llm.meeting_context import (
    map_meeting_context_chunk,
    reduce_meeting_context,
    resolve_meeting_context_model,
)
from src.llm.providers.base import LLMProvider
from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider

ProgressCallback = Callable[..., None]


@dataclass
class MeetingContextRunResult:
    ok: bool
    dry_run: bool
    turn_count: int = 0
    chunk_count: int = 0
    model_id: str = ""
    error: str = ""
    issues: list[str] = field(default_factory=list)
    apply: ApplyMeetingContextResult | None = None
    hash_skip: bool = False
    embed_only: bool = False
    embedded: bool = False
    document: MeetingContextDocument | None = None
    duration_sec: float | None = None
    duration_label: str = ""
    stage: str = "export"


def _write_audit(meeting, payload: dict[str, Any]) -> None:
    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {})}
    previous = metadata.get("meeting_context") if isinstance(metadata.get("meeting_context"), dict) else {}
    metadata["meeting_context"] = {**previous, **payload}
    metadata["meeting_context_status"] = payload.get("status") or previous.get("status") or ""
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])


def _excerpt_by_id(turns) -> dict[UUID, str]:
    return {turn.turn_id: turn.text for turn in turns}


def run_meeting_context(
    meeting,
    *,
    apply: bool = False,
    dry_run: bool | None = None,
    provider: LLMProvider | None = None,
    model: str | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    on_progress: ProgressCallback | None = None,
    max_turns: int = CHUNK_MAX_TURNS,
    max_chars: int = CHUNK_MAX_CHARS,
) -> MeetingContextRunResult:
    """
    Full meeting-context pipeline.

    Safe default: dry_run (no MeetingSummary writes). Pass apply=True to write.
    Empty transcript → fail without apply. Contradiction retrieval is not invoked.
    Does not create or modify EntitySummary.
    """
    if dry_run is None:
        dry_run = not apply
    else:
        dry_run = bool(dry_run)
        apply = not dry_run

    export = export_meeting_context(meeting, max_turns=max_turns, max_chars=max_chars)
    result = MeetingContextRunResult(
        ok=True,
        dry_run=dry_run,
        turn_count=len(export.turns),
        chunk_count=len(export.chunks),
        stage="export",
    )
    start_time = time.perf_counter()

    def _finish(audit: dict[str, Any]) -> None:
        dur_sec = round(time.perf_counter() - start_time, 3)
        dur_lbl = format_duration_label(dur_sec)
        result.duration_sec = dur_sec
        result.duration_label = dur_lbl
        audit["duration_sec"] = dur_sec
        audit["duration_label"] = dur_lbl
        audit["chunks_total"] = result.chunk_count
        audit["transcript_input_hash"] = export.transcript_input_hash
        _write_audit(meeting, audit)

    if not export.turns:
        result.ok = False
        result.error = "no speaker turns to summarize"
        result.stage = "export"
        _finish(
            {
                "ran_at": datetime.now(timezone.utc).isoformat(),
                "dry_run": dry_run,
                "status": "failed",
                "stage": "export",
                "error": result.error,
                "turn_count": 0,
                "chunk_count": 0,
            }
        )
        return result

    if on_progress is not None:
        on_progress(chunks_processed=0, chunks_total=len(export.chunks), stage="export")

    existing = current_meeting_summary(meeting)
    model_id = (model or "").strip()
    can_hash_skip = hashes_match_current(
        existing,
        transcript_input_hash=export.transcript_input_hash,
        model_id=model_id or None,
    )

    try:
        if not can_hash_skip:
            if not model_id:
                if provider is not None and not isinstance(provider, OpenAICompatibleProvider):
                    model_id = "injected"
                else:
                    model_id = resolve_meeting_context_model(
                        model=None,
                        provider=provider if isinstance(provider, OpenAICompatibleProvider) else None,
                    )
        elif existing is not None:
            model_id = existing.model_name or model_id
    except Exception as exc:  # noqa: BLE001
        result.ok = False
        result.error = f"model resolution failed: {exc}"
        result.stage = "export"
        _finish(
            {
                "ran_at": datetime.now(timezone.utc).isoformat(),
                "dry_run": dry_run,
                "status": "failed",
                "stage": "export",
                "error": result.error,
                "turn_count": result.turn_count,
            }
        )
        return result

    result.model_id = model_id
    audit: dict[str, Any] = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "turn_count": result.turn_count,
        "chunk_count": result.chunk_count,
        "model_id": model_id,
        "status": "ok",
        "pipeline_version": MEETING_CONTEXT_PIPELINE_VERSION,
        "stage": "export",
    }

    document: MeetingContextDocument | None = None
    if can_hash_skip and existing is not None:
        result.hash_skip = True
        result.embed_only = True
        result.stage = "embed"
        audit["status"] = "hash_skip"
        audit["stage"] = "embed"
    else:
        mapped: list[MeetingContextChunk] = []
        result.stage = "map"
        audit["stage"] = "map"
        for index, request_chunk in enumerate(export.chunks):
            chunk_id = f"c{index}"
            try:
                mapped_chunk, _completions = map_meeting_context_chunk(
                    chunk_id=chunk_id,
                    turns=request_chunk,
                    provider=provider,
                    model=model_id,
                )
            except Exception as exc:  # noqa: BLE001
                result.ok = False
                result.error = f"map {chunk_id}: {exc}"
                result.stage = "map"
                audit["status"] = "failed"
                audit["stage"] = "map"
                audit["error"] = result.error
                _finish(audit)
                return result
            validated_chunk, chunk_issues = validate_meeting_context_chunk(
                chunk_id=chunk_id,
                request_turns=request_chunk,
                response=mapped_chunk,
            )
            if validated_chunk is None:
                result.ok = False
                result.issues = [f"{issue.code}: {issue.message}" for issue in chunk_issues]
                result.error = f"map {chunk_id}: validation failed"
                result.stage = "validate"
                audit["status"] = "validation_failed"
                audit["stage"] = "validate"
                audit["error"] = result.error
                audit["issues"] = result.issues
                _finish(audit)
                return result
            mapped.append(validated_chunk)
            if on_progress is not None:
                on_progress(
                    chunks_processed=index + 1,
                    chunks_total=len(export.chunks),
                    stage="map",
                )

        result.stage = "reduce"
        audit["stage"] = "reduce"
        try:
            document, _completions = reduce_meeting_context(
                mapped,
                provider=provider,
                model=model_id,
            )
        except Exception as exc:  # noqa: BLE001
            result.ok = False
            result.error = f"reduce: {exc}"
            audit["status"] = "failed"
            audit["error"] = result.error
            _finish(audit)
            return result

        result.stage = "validate"
        validated = validate_meeting_context_document(
            chunks=mapped,
            response=document,
            allowed_turn_ids=set(export.allowed_turn_ids),
            excerpt_by_id=_excerpt_by_id(export.turns),
        )
        if not validated.ok or validated.document is None:
            result.ok = False
            result.issues = [f"{issue.code}: {issue.message}" for issue in validated.issues]
            result.error = "reduce: validation failed"
            audit["status"] = "validation_failed"
            audit["stage"] = "validate"
            audit["error"] = result.error
            audit["issues"] = result.issues
            _finish(audit)
            return result
        document = validated.document
        result.document = document

        result.stage = "apply"
        audit["stage"] = "apply"
        apply_result = apply_meeting_context(
            meeting,
            document,
            transcript_input_hash=export.transcript_input_hash,
            model_id=model_id,
            dry_run=dry_run,
        )
        result.apply = apply_result
        audit["apply"] = {
            "created": apply_result.created,
            "updated": apply_result.updated,
            "skipped": apply_result.skipped,
            "marked_stale": apply_result.marked_stale,
        }

    if dry_run:
        result.stage = "apply"
        audit["status"] = "ok"
        audit["stage"] = "apply"
        _finish(audit)
        return result

    result.stage = "embed"
    audit["stage"] = "embed"
    row = current_meeting_summary(meeting)
    if row is None:
        result.ok = False
        result.error = "meeting context apply produced no row"
        audit["status"] = "failed"
        audit["error"] = result.error
        _finish(audit)
        return result

    encoder = embedding_provider
    try:
        if encoder is None:
            from apps.analysis.entity_embedding_job_runner import build_embedding_provider

            encoder = build_embedding_provider(load_meeting_context_embedding_cohort())
        embed_result = embed_meeting_summary(
            row,
            provider=encoder,
            cohort=load_meeting_context_embedding_cohort(),
        )
    except Exception as exc:  # noqa: BLE001
        result.ok = False
        result.error = f"embed: {exc}"
        result.stage = "embed"
        audit["status"] = "failed"
        audit["stage"] = "embed"
        audit["error"] = result.error
        _finish(audit)
        return result

    result.embedded = embed_result.embedded or embed_result.skipped_current
    audit["status"] = "ok"
    audit["embedded"] = result.embedded
    audit["embed_skipped_current"] = embed_result.skipped_current
    if result.hash_skip:
        audit["status"] = "hash_skip"
    _finish(audit)
    return result
