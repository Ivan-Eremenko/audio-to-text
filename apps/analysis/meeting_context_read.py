"""Permission-scoped reads of MeetingSummary context coverage."""

from __future__ import annotations

from typing import Any

from apps.analysis.meeting_context_apply import current_meeting_summary, row_is_gate_eligible
from apps.analysis.meeting_context_export import export_meeting_context
from apps.analysis.models import MeetingSummary
from apps.meetings.models import Meeting
from apps.projects.permissions import get_accessible_meetings
from src.contracts.meeting_context import (
    DEFAULT_CONTEXT_ELIGIBLE_MIN_RATIO,
    MEETING_CONTEXT_STUB_MODEL_NAME,
)
from src.embeddings.cohort import load_meeting_context_embedding_cohort


def accessible_meeting_summaries(user, project):
    meeting_ids = get_accessible_meetings(user).filter(project=project).values("id")
    return MeetingSummary.objects.filter(
        meeting_id__in=meeting_ids,
        meeting__project=project,
    )


def is_gate_eligible_for_meeting(meeting) -> bool:
    row = current_meeting_summary(meeting)
    if row is None:
        return False
    export = export_meeting_context(meeting)
    return row_is_gate_eligible(row, expected_transcript_hash=export.transcript_input_hash)


def classify_meeting_context_row(row: MeetingSummary | None, *, expected_transcript_hash: str) -> str:
    if row is None:
        return "missing"
    if (row.model_name or "").strip() == MEETING_CONTEXT_STUB_MODEL_NAME:
        return "stub_only"
    if row.is_stale or (row.transcript_input_hash or "") != expected_transcript_hash:
        return "stale"
    if row.embedding is None or not row.embedded_at:
        return "unembedded"
    if row_is_gate_eligible(row, expected_transcript_hash=expected_transcript_hash):
        return "eligible"
    return "unembedded"


def classify_meeting_context_row_stored(row: MeetingSummary | None) -> str:
    """Classify from stored fields only; does not re-hash the transcript."""
    expected = "" if row is None else (row.transcript_input_hash or "")
    return classify_meeting_context_row(row, expected_transcript_hash=expected)


def evaluate_coverage_gate(
    counts: dict[str, Any],
    *,
    eligible_min_ratio: float | None = None,
) -> dict[str, Any]:
    """Project-level pin gate. Missing rows stay fail-open unavailable per pair."""
    total = int(counts.get("total_meetings") or 0)
    eligible = int(counts.get("eligible") or 0)
    ratio = (eligible / total) if total else 0.0
    minimum = (
        DEFAULT_CONTEXT_ELIGIBLE_MIN_RATIO
        if eligible_min_ratio is None
        else float(eligible_min_ratio)
    )
    blockers: list[str] = []
    if total <= 0:
        blockers.append("no_meetings")
    elif ratio < minimum:
        blockers.append("eligible_ratio")
    return {
        "eligible_ratio": ratio,
        "eligible_min_ratio": minimum,
        "passed": not blockers,
        "blockers": blockers,
        "stub_only": int(counts.get("stub_only") or 0),
        "stale": int(counts.get("stale") or 0),
        "unembedded": int(counts.get("unembedded") or 0),
        "missing": int(counts.get("missing") or 0),
    }


def project_meeting_context_coverage(project, *, user=None) -> dict:
    """Counts: eligible / stale / missing / stub_only / unembedded."""
    meetings = Meeting.objects.filter(project=project)
    if user is not None:
        meetings = get_accessible_meetings(user).filter(project=project)
    meetings = list(meetings)
    cohort = load_meeting_context_embedding_cohort()
    # Coverage is informational. This tree has no contradiction topic gate.
    mode = "shadow"
    promotion_status = "uncalibrated"
    gate_enabled = False
    eligible_min_ratio = DEFAULT_CONTEXT_ELIGIBLE_MIN_RATIO
    counts = {
        "eligible": 0,
        "stale": 0,
        "missing": 0,
        "stub_only": 0,
        "unembedded": 0,
        "total_meetings": len(meetings),
        "embedding_pipeline_version": cohort.pipeline_version,
        "gate_enabled": gate_enabled,
        "mode": mode,
        "promotion_status": promotion_status,
    }
    by_meeting = {
        row.meeting_id: row
        for row in MeetingSummary.objects.filter(meeting__in=meetings)
    }
    for meeting in meetings:
        export = export_meeting_context(meeting)
        bucket = classify_meeting_context_row(
            by_meeting.get(meeting.id),
            expected_transcript_hash=export.transcript_input_hash,
        )
        counts[bucket] += 1
    coverage_gate = evaluate_coverage_gate(
        counts, eligible_min_ratio=eligible_min_ratio
    )
    counts["eligible_ratio"] = coverage_gate["eligible_ratio"]
    counts["coverage_gate"] = coverage_gate
    return counts
