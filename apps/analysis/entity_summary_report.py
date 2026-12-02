"""UI report builder for EntitySummary generation runs."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from apps.analysis.entity_summary_apply import ApplyEntitySummaryResult
from apps.analysis.entity_summary_export import _speaker_label
from apps.analysis.models import EntitySummary, MeetingAnalysisState
from apps.meetings.formatting import format_duration_label
from src.contracts.entity_summary import EntitySummaryOutputItem

ENTITY_SUMMARY_REPORT_TAG = "entity-summary-report"
ENTITY_SUMMARY_REPORT_SESSION_KEY = "entity_summary_report"
SUMMARY_TEXT_PREVIEW_MAX = 180
REPORT_KIND = "entity_summary"


def _truncate(text: str, *, max_length: int = SUMMARY_TEXT_PREVIEW_MAX) -> str:
    value = " ".join(str(text or "").split()).strip()
    if len(value) <= max_length:
        return value
    return value[: max_length - 1] + "…"


def live_entity_summary_report_items(meeting) -> list[dict[str, str]]:
    """Build report rows from current EntitySummary rows (includes summary_id).

    ``summary_text`` is kept full so the meeting-detail modal can show complete
    summaries (panel previews remain truncated separately).
    """
    rows = (
        EntitySummary.objects.filter(meeting=meeting)
        .select_related("entity", "meeting_speaker", "meeting_speaker__speaker")
        .order_by("entity__canonical_name", "id")
    )
    items: list[dict[str, str]] = []
    for row in rows:
        items.append(
            {
                "summary_id": str(row.id),
                "entity_id": str(row.entity_id),
                "entity_name": row.entity.canonical_name,
                "speaker_label": _speaker_label(row.meeting_speaker),
                "category": str(row.entity.category or ""),
                "relation_type": row.relation_type or "",
                "summary_text": " ".join(str(row.summary_text or "").split()).strip(),
            }
        )
    return items


def with_live_entity_summary_items(
    meeting,
    report: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Replace report items with live DB rows so the UI can select/delete by id.

    When there is no stored report but live ``EntitySummary`` rows exist, build a
    minimal report so the meeting-detail modal can still open.
    """
    items = live_entity_summary_report_items(meeting)
    if not report:
        if not items:
            return None
        return {
            "kind": REPORT_KIND,
            "ran_at": "",
            "triple_count": len(items),
            "created": len(items),
            "model_id": "",
            "items": items,
        }
    return {
        **report,
        "kind": REPORT_KIND,
        "items": items,
        "created": len(items),
    }


def build_entity_summary_json_export(meeting) -> dict[str, Any]:
    """
    Full JSON export of live EntitySummary rows for a meeting.

    Unlike the UI report, ``summary_text`` is not truncated and identity fields
    are included for downstream tooling.
    """
    model_id = ""
    ran_at = ""
    duration_sec = None
    duration_label = ""
    try:
        metadata = meeting.analysis_state.metadata or {}
    except MeetingAnalysisState.DoesNotExist:
        metadata = {}
    audit = metadata.get("entity_summary")
    if isinstance(audit, dict):
        model_id = str(audit.get("model_id") or "")
        ran_at = str(audit.get("ran_at") or "")
        duration_sec = audit.get("duration_sec")
        duration_label = str(audit.get("duration_label") or "")
        stored = audit.get("ui_report")
        if isinstance(stored, dict):
            model_id = model_id or str(stored.get("model_id") or "")
            ran_at = ran_at or str(stored.get("ran_at") or "")
            if duration_sec is None:
                duration_sec = stored.get("duration_sec")
            duration_label = duration_label or str(stored.get("duration_label") or "")

    rows = (
        EntitySummary.objects.filter(meeting=meeting)
        .select_related("entity", "meeting_speaker", "meeting_speaker__speaker")
        .order_by("entity__canonical_name", "id")
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        items.append(
            {
                "summary_id": str(row.id),
                "entity_id": str(row.entity_id),
                "entity_name": row.entity.canonical_name,
                "category": str(row.entity.category or ""),
                "meeting_speaker_id": (
                    str(row.meeting_speaker_id) if row.meeting_speaker_id else None
                ),
                "speaker_label": _speaker_label(row.meeting_speaker),
                "relation_type": row.relation_type or "",
                "summary_text": row.summary_text or "",
                "source_refs": row.source_refs or [],
            }
        )

    export_payload: dict[str, Any] = {
        "kind": REPORT_KIND,
        "meeting_id": str(meeting.id),
        "meeting_title": meeting.title or "",
        "sample_id": meeting.sample_id or "",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "ran_at": ran_at,
        "model_id": model_id,
        "triple_count": len(items),
        "items": items,
    }
    if duration_sec is not None:
        export_payload["duration_sec"] = duration_sec
    if duration_label:
        export_payload["duration_label"] = duration_label
    return export_payload


def build_entity_summary_ui_report(
    *,
    response_items: list[EntitySummaryOutputItem],
    apply: ApplyEntitySummaryResult | None,
    triple_count: int | None = None,
    model_id: str = "",
    ran_at: str | None = None,
    duration_sec: float | None = None,
    duration_label: str = "",
) -> dict[str, Any]:
    """
    Build a compact JSON report for notifications / meeting detail.

    Items are a flat list of (entity, speaker, relation, summary preview).
    Prefer ``with_live_entity_summary_items`` after apply so rows include summary_id.
    """
    created = apply.created if apply is not None else len(response_items)
    total = triple_count if triple_count is not None else len(response_items)

    items: list[dict[str, str]] = []
    for item in response_items:
        items.append(
            {
                "entity_name": item.canonical_name,
                "speaker_label": item.speaker_label or "Unknown speaker",
                "category": str(item.category or ""),
                "relation_type": item.relation_type,
                "summary_text": _truncate(item.summary_text),
            }
        )

    if duration_sec is not None and not duration_label:
        duration_label = format_duration_label(duration_sec)

    report: dict[str, Any] = {
        "kind": REPORT_KIND,
        "ran_at": ran_at or datetime.now(timezone.utc).isoformat(),
        "triple_count": total,
        "created": created,
        "model_id": model_id or "",
        "items": items,
    }
    if duration_sec is not None:
        report["duration_sec"] = float(duration_sec)
    if duration_label:
        report["duration_label"] = str(duration_label)
    return report


def _report_items_missing_category(items: list[Any]) -> bool:
    """True when any item lacks category (pre-category stored reports)."""
    if not items:
        return False
    for item in items:
        if not isinstance(item, dict):
            return True
        if not str(item.get("category") or "").strip():
            return True
    return False


def _response_items_from_audit(audit: dict[str, Any]) -> list[EntitySummaryOutputItem]:
    response_items: list[EntitySummaryOutputItem] = []
    for chunk in audit.get("response_chunks") or []:
        if not isinstance(chunk, dict):
            continue
        for raw in chunk.get("items") or []:
            if not isinstance(raw, dict):
                continue
            try:
                response_items.append(EntitySummaryOutputItem.model_validate(raw))
            except Exception:  # noqa: BLE001 — skip malformed audit rows
                continue
    return response_items


def ui_report_from_audit(audit: dict[str, Any] | None) -> dict[str, Any] | None:
    """Return a stored ui_report from audit metadata, or rebuild from response chunks."""
    if not audit:
        return None
    status = audit.get("status")
    if status not in {"ok", "empty"}:
        return None

    duration_sec = audit.get("duration_sec")
    duration_label = audit.get("duration_label")
    if duration_sec is not None and not duration_label:
        duration_label = format_duration_label(duration_sec)

    stored = audit.get("ui_report")
    stored_ok = isinstance(stored, dict) and isinstance(stored.get("items"), list)
    if stored_ok and not _report_items_missing_category(stored.get("items") or []):
        if stored.get("kind") != REPORT_KIND:
            stored = {**stored, "kind": REPORT_KIND}
        if duration_sec is not None and "duration_sec" not in stored:
            stored = {**stored, "duration_sec": duration_sec}
        if duration_label and "duration_label" not in stored:
            stored = {**stored, "duration_label": duration_label}
        return stored

    response_items = _response_items_from_audit(audit)
    apply_payload = audit.get("apply") or {}
    apply = ApplyEntitySummaryResult(
        created=int(apply_payload.get("created") or len(response_items)),
        dry_run=bool(apply_payload.get("dry_run")),
        group_ids=[str(gid) for gid in (apply_payload.get("group_ids") or [])],
    )

    if response_items or status == "empty":
        return build_entity_summary_ui_report(
            response_items=response_items,
            apply=apply,
            triple_count=int(audit.get("triple_count") or len(response_items)),
            model_id=str(audit.get("model_id") or ""),
            ran_at=audit.get("ran_at"),
            duration_sec=duration_sec,
            duration_label=duration_label,
        )

    if stored_ok:
        if stored.get("kind") != REPORT_KIND:
            stored = {**stored, "kind": REPORT_KIND}
        if duration_sec is not None and "duration_sec" not in stored:
            stored = {**stored, "duration_sec": duration_sec}
        if duration_label and "duration_label" not in stored:
            stored = {**stored, "duration_label": duration_label}
        return stored
    return None
