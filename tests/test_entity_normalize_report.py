"""Unit tests for normalize UI report builder."""

from __future__ import annotations

from uuid import uuid4

from apps.analysis.entity_normalize_apply import ApplyChange, ApplyNormalizeResult
from apps.analysis.entity_normalize_report import (
    build_normalize_ui_report,
    ui_report_from_audit,
)
from apps.analysis.models import EntityCategory
from src.contracts.perplexity_normalize import EntityNormalizeItem


def _item(
    *,
    canonical: str,
    normalized: str | None = None,
    corrected: bool = False,
    category: str = EntityCategory.SYSTEM,
) -> EntityNormalizeItem:
    name = normalized if normalized is not None else canonical
    return EntityNormalizeItem(
        id=uuid4(),
        canonical_name=canonical,
        category=category,
        quote=canonical,
        perplexity_normalize_entity=name,
        name_corrected=corrected,
    )


def test_build_normalize_ui_report_groups_rename_merge_unchanged() -> None:
    renamed = _item(canonical="LankGraph", normalized="LangGraph", corrected=True)
    merged = _item(canonical="langgraph", normalized="LangGraph", corrected=True)
    unchanged = _item(canonical="Python", corrected=False)

    apply = ApplyNormalizeResult(
        renamed=1,
        merged=1,
        skipped=1,
        dry_run=False,
        changes=[
            ApplyChange(
                action="rename",
                source_id=str(renamed.id),
                target_id=str(renamed.id),
                old_name="LankGraph",
                new_name="LangGraph",
            ),
            ApplyChange(
                action="merge",
                source_id=str(merged.id),
                target_id=str(uuid4()),
                old_name="langgraph",
                new_name="LangGraph",
            ),
        ],
    )

    report = build_normalize_ui_report(
        response_items=[renamed, merged, unchanged],
        apply=apply,
        entity_count=3,
        ran_at="2026-07-29T00:00:00+00:00",
    )

    assert report["entity_count"] == 3
    assert report["renamed"] == 1
    assert report["merged"] == 1
    assert report["unchanged"] == 1
    assert report["ran_at"] == "2026-07-29T00:00:00+00:00"
    actions = [row["action"] for row in report["items"]]
    assert actions == ["rename", "merge", "unchanged"]
    assert report["items"][0]["old_name"] == "LankGraph"
    assert report["items"][0]["new_name"] == "LangGraph"
    assert report["items"][2]["old_name"] == "Python"


def test_ui_report_from_audit_uses_stored_payload() -> None:
    stored = {
        "entity_count": 1,
        "renamed": 0,
        "merged": 0,
        "unchanged": 1,
        "items": [
            {
                "id": "x",
                "category": "system",
                "action": "unchanged",
                "old_name": "Python",
                "new_name": "Python",
            }
        ],
    }
    assert ui_report_from_audit({"status": "ok", "ui_report": stored}) == stored
    assert ui_report_from_audit({"status": "failed", "ui_report": stored}) is None
