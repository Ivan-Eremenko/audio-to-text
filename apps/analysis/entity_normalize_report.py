"""UI report builder for entity-name normalize runs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from apps.analysis.entity_normalize_apply import ApplyChange, ApplyNormalizeResult
from src.contracts.perplexity_normalize import EntityNormalizeItem

ENTITY_NORMALIZE_REPORT_TAG = "entity-normalize-report"
ENTITY_NORMALIZE_REPORT_SESSION_KEY = "entity_normalize_report"


def build_normalize_ui_report(
    *,
    response_items: list[EntityNormalizeItem],
    apply: ApplyNormalizeResult | None,
    entity_count: int | None = None,
    ran_at: str | None = None,
) -> dict[str, Any]:
    """
    Build a compact JSON report for notifications / meeting detail.

    Items are ordered: renamed, merged, then unchanged.
    """
    changes_by_id: dict[str, ApplyChange] = {}
    if apply is not None:
        for change in apply.changes:
            if change.action in {"rename", "merge"}:
                changes_by_id[str(change.source_id)] = change

    renamed_items: list[dict[str, str]] = []
    merged_items: list[dict[str, str]] = []
    unchanged_items: list[dict[str, str]] = []

    for item in response_items:
        item_id = str(item.id)
        change = changes_by_id.get(item_id)
        if change is not None:
            entry = {
                "id": item_id,
                "category": item.category,
                "action": change.action,
                "old_name": change.old_name,
                "new_name": change.new_name,
            }
            if change.action == "rename":
                renamed_items.append(entry)
            else:
                merged_items.append(entry)
            continue

        unchanged_items.append(
            {
                "id": item_id,
                "category": item.category,
                "action": "unchanged",
                "old_name": item.canonical_name,
                "new_name": item.perplexity_normalize_entity or item.canonical_name,
            }
        )

    renamed = apply.renamed if apply else len(renamed_items)
    merged = apply.merged if apply else len(merged_items)
    total = entity_count if entity_count is not None else len(response_items)
    unchanged = max(0, total - renamed - merged)

    return {
        "ran_at": ran_at or datetime.now(timezone.utc).isoformat(),
        "entity_count": total,
        "renamed": renamed,
        "merged": merged,
        "unchanged": unchanged,
        "items": renamed_items + merged_items + unchanged_items,
    }


def ui_report_from_audit(audit: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a stored ui_report from audit metadata, or rebuild from apply/chunks."""
    if not audit or audit.get("status") != "ok":
        return None

    stored = audit.get("ui_report")
    if isinstance(stored, dict) and isinstance(stored.get("items"), list):
        return stored

    apply_payload = audit.get("apply") or {}
    changes_raw = apply_payload.get("changes") or []
    changes = [
        ApplyChange(
            action=str(row.get("action") or "noop"),
            source_id=str(row.get("source_id") or ""),
            target_id=(str(row["target_id"]) if row.get("target_id") else None),
            old_name=str(row.get("old_name") or ""),
            new_name=str(row.get("new_name") or ""),
        )
        for row in changes_raw
        if isinstance(row, dict)
    ]
    apply = ApplyNormalizeResult(
        renamed=int(apply_payload.get("renamed") or 0),
        merged=int(apply_payload.get("merged") or 0),
        skipped=int(apply_payload.get("skipped") or 0),
        changes=changes,
        dry_run=bool(apply_payload.get("dry_run")),
    )

    response_items: list[EntityNormalizeItem] = []
    for chunk in audit.get("response_chunks") or []:
        if not isinstance(chunk, dict):
            continue
        for raw in chunk.get("entities") or []:
            if not isinstance(raw, dict):
                continue
            try:
                response_items.append(EntityNormalizeItem.model_validate(raw))
            except Exception:  # noqa: BLE001 — skip malformed audit rows
                continue

    if not response_items and not changes:
        return None

    return build_normalize_ui_report(
        response_items=response_items,
        apply=apply,
        entity_count=int(audit.get("entity_count") or len(response_items)),
        ran_at=audit.get("ran_at"),
    )
