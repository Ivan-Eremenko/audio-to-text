"""Meeting-level orchestrator: export → Perplexity chunks → validate → apply."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from apps.analysis.entity_normalize_apply import (
    ApplyNormalizeResult,
    apply_entity_normalizations,
)
from apps.analysis.entity_normalize_export import (
    DEFAULT_CHUNK_SIZE,
    export_meeting_entities_for_normalize,
)
from apps.analysis.entity_normalize_report import build_normalize_ui_report
from apps.analysis.entity_normalize_validate import (
    ValidatedNormalizeResult,
    validate_normalize_response,
)
from apps.analysis.services import get_or_create_analysis_state
from src.contracts.perplexity_normalize import EntityNormalizeBatch, EntityNormalizeItem
from src.llm.perplexity_normalize import normalize_entity_batch
from src.llm.providers.base import LLMProvider


@dataclass
class MeetingNormalizeRunResult:
    ok: bool
    dry_run: bool
    entity_count: int = 0
    chunk_count: int = 0
    error: str = ""
    issues: list[str] = field(default_factory=list)
    apply: ApplyNormalizeResult | None = None
    response_items: list[EntityNormalizeItem] = field(default_factory=list)

    @property
    def renamed(self) -> int:
        return self.apply.renamed if self.apply else 0

    @property
    def merged(self) -> int:
        return self.apply.merged if self.apply else 0


def _serialize_batch(batch: EntityNormalizeBatch) -> dict[str, Any]:
    return batch.model_dump(mode="json")


def _write_audit(meeting, payload: dict[str, Any]) -> None:
    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {})}
    metadata["perplexity_normalize"] = payload
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])


def run_meeting_entity_normalize(
    meeting,
    *,
    apply: bool = False,
    dry_run: bool | None = None,
    scope: str = "non_rejected",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    provider: LLMProvider | None = None,
    model: str | None = None,
) -> MeetingNormalizeRunResult:
    """
    Full meeting normalize pipeline.

    Safe default: dry_run (no DB writes for rename/merge). Pass apply=True to write.
    Chunks are processed sequentially; apply runs once after all chunks validate.
    Any chunk API/parse/validate failure → fail-closed, no dictionary writes.
    """
    if dry_run is None:
        dry_run = not apply
    else:
        dry_run = bool(dry_run)
        apply = not dry_run

    export = export_meeting_entities_for_normalize(
        meeting,
        scope=scope,
        chunk_size=chunk_size,
    )
    result = MeetingNormalizeRunResult(
        ok=True,
        dry_run=dry_run,
        entity_count=export.entity_count,
        chunk_count=len(export.chunks),
    )

    audit: dict[str, Any] = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "dry_run": dry_run,
        "entity_count": export.entity_count,
        "chunk_count": len(export.chunks),
        "scope": scope,
        "request_chunks": [],
        "response_chunks": [],
        "status": "ok",
    }

    if export.entity_count == 0:
        audit["status"] = "empty"
        _write_audit(meeting, audit)
        result.apply = ApplyNormalizeResult(dry_run=dry_run)
        return result

    validated_items: list[EntityNormalizeItem] = []

    for index, request_chunk in enumerate(export.chunks):
        audit["request_chunks"].append(_serialize_batch(request_chunk))
        try:
            response_chunk, _completions = normalize_entity_batch(
                request_chunk,
                provider=provider,
                model=model,
            )
        except Exception as exc:  # noqa: BLE001 — fail-closed for any client/SO error
            result.ok = False
            result.error = f"chunk {index}: {exc}"
            audit["status"] = "failed"
            audit["error"] = result.error
            _write_audit(meeting, audit)
            return result

        audit["response_chunks"].append(_serialize_batch(response_chunk))
        validated: ValidatedNormalizeResult = validate_normalize_response(
            request_chunk,
            response_chunk,
        )
        if not validated.ok:
            result.ok = False
            result.issues = [
                f"{issue.code}: {issue.message}" for issue in validated.issues
            ]
            result.error = f"chunk {index}: validation failed"
            audit["status"] = "validation_failed"
            audit["issues"] = result.issues
            _write_audit(meeting, audit)
            return result

        validated_items.extend(validated.items)

    result.response_items = validated_items
    apply_result = apply_entity_normalizations(
        validated_items,
        meeting=meeting,
        dry_run=dry_run,
    )
    result.apply = apply_result
    audit["apply"] = {
        "renamed": apply_result.renamed,
        "merged": apply_result.merged,
        "skipped": apply_result.skipped,
        "dry_run": apply_result.dry_run,
        "changes": [asdict(change) for change in apply_result.changes],
    }
    audit["ui_report"] = build_normalize_ui_report(
        response_items=validated_items,
        apply=apply_result,
        entity_count=export.entity_count,
        ran_at=audit["ran_at"],
    )
    _write_audit(meeting, audit)
    return result
