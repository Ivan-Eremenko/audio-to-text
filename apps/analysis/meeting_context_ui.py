"""UI helpers for the meeting-detail meeting-context control strip."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from django.contrib import messages
from django.db.models import Prefetch
from django.utils.translation import gettext as _
from django.utils.translation import gettext_lazy as _lazy

from apps.analysis.meeting_context_apply import current_meeting_summary
from apps.analysis.meeting_context_export import export_meeting_context
from apps.analysis.meeting_context_jobs import (
    enqueue_block_reason,
    get_active_meeting_context_job_for_meeting,
    get_latest_meeting_context_job_for_meeting,
)
from apps.analysis.meeting_context_models import (
    MeetingContextModelCatalog,
    load_meeting_context_model_catalog,
)
from apps.analysis.meeting_context_read import (
    classify_meeting_context_row,
    classify_meeting_context_row_stored,
)
from apps.analysis.models import MeetingSummary, MeetingSummaryRunJob
from apps.analysis.services import sanitize_ner_error_message
from apps.diarization.models import SpeakerTurn
from apps.projects.permissions import can_edit_meeting
from src.contracts.meeting_context import MEETING_CONTEXT_STUB_MODEL_NAME

MEETING_CONTEXT_CTRL_MESSAGE_TAG = "meeting-context-ctrl"
MEETING_CONTEXT_SEEN_JOB_ERRORS_KEY = "meeting_context_seen_job_errors"
_SEEN_JOB_ERROR_LIMIT = 50

MEETING_CONTEXT_CONFIRM_GENERATE = _lazy(
    "Generate meeting context for this meeting? Click Cancel if this was accidental."
)
MEETING_CONTEXT_CONFIRM_RETRY = _lazy(
    "Retry meeting context for this meeting? Click Cancel if this was accidental."
)
MEETING_CONTEXT_CONFIRM_REFRESH = _lazy(
    "Refresh meeting context? The current context stays available until the "
    "new one succeeds. Click Cancel to abort."
)

_STAGE_ORDER = ("export", "map", "reduce", "validate", "apply", "embed")

_STAGE_LABELS = {
    "export": _lazy("Export"),
    "map": _lazy("Map"),
    "reduce": _lazy("Reduce"),
    "validate": _lazy("Validate"),
    "apply": _lazy("Apply"),
    "embed": _lazy("Embed"),
}

_STAGE_BLURBS = {
    "export": _lazy("read speaker turns and split the transcript into chunks"),
    "map": _lazy("the model writes a short summary of each chunk"),
    "reduce": _lazy("merge chunk summaries into one meeting overview"),
    "validate": _lazy("check that the overview has the required structure"),
    "apply": _lazy("save the meeting context"),
    "embed": _lazy("compute the topic vector for compatibility"),
}

_QUEUED_STAGE_HELP = _lazy(
    "Waiting for a worker. First step is Export: read the transcript and split it into chunks."
)


@dataclass(frozen=True)
class MeetingContextPipelineStep:
    key: str
    label: str
    blurb: str
    is_current: bool


_CLASSIFICATION_STATUS = {
    "missing": "missing",
    "stub_only": "missing",
    "stale": "stale",
    "unembedded": "unembedded",
    "eligible": "ready",
}


@dataclass(frozen=True)
class MeetingContextUiState:
    """Template-facing state for ``#meeting-context-ctrl``."""

    status_code: str
    status_label: str
    classification: str
    has_transcript: bool
    can_edit: bool
    can_start: bool
    show_start_button: bool
    action_label: str
    confirm_message: str
    start_blocked_reason: str
    pollable: bool
    active_job: MeetingSummaryRunJob | None
    latest_job: MeetingSummaryRunJob | None
    job_status: str
    job_status_label: str
    job_error: str
    stage: str
    stage_label: str
    stage_help: str
    chunks_processed: int
    chunks_total: int
    chunks_help: str
    pipeline_steps: tuple[MeetingContextPipelineStep, ...]
    summary: MeetingSummary | None
    has_viewable_summary: bool
    generated_at: object | None
    model_name: str
    model_choices: tuple[str, ...]
    model_default: str
    models_error: str


@dataclass(frozen=True)
class MeetingContextListChip:
    """Template-facing status chip for the meetings list."""

    status_code: str
    status_label: str
    chip_class: str


_LIST_CHIP_CLASSES = {
    "ready": "ner-done",
    "queued": "ner-rev",
    "running": "ner-run",
    "stale": "ner-rev",
    "unembedded": "ner-rev",
    "error": "ner-err",
    "missing": "ner-pend",
}


@dataclass(frozen=True)
class MeetingContextWorkstreamView:
    name: str
    description: str


@dataclass(frozen=True)
class MeetingContextPanelView:
    """Template-facing stored MeetingSummary without provenance UUIDs."""

    summary_text: str
    purpose: str
    workstreams: tuple[MeetingContextWorkstreamView, ...]
    decisions_or_outcomes: tuple[str, ...]
    central_domain_terms: tuple[str, ...]
    incidental_terms: tuple[str, ...]
    model_name: str
    generated_at: object | None


def _clean_text_items(values) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in values or []:
        text = str(item).strip()
        if text:
            cleaned.append(text)
    return tuple(cleaned)


def is_viewable_meeting_summary(summary: MeetingSummary | None) -> bool:
    if summary is None:
        return False
    if (summary.model_name or "").strip() == MEETING_CONTEXT_STUB_MODEL_NAME:
        return False
    return bool((summary.summary_text or "").strip())


def meeting_context_panel_view(
    summary: MeetingSummary | None,
) -> MeetingContextPanelView | None:
    if not is_viewable_meeting_summary(summary):
        return None
    assert summary is not None
    workstreams: list[MeetingContextWorkstreamView] = []
    for item in summary.workstreams or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        workstreams.append(
            MeetingContextWorkstreamView(
                name=name,
                description=str(item.get("description") or "").strip(),
            )
        )
    return MeetingContextPanelView(
        summary_text=(summary.summary_text or "").strip(),
        purpose=(summary.purpose or "").strip(),
        workstreams=tuple(workstreams),
        decisions_or_outcomes=_clean_text_items(summary.decisions_or_outcomes),
        central_domain_terms=_clean_text_items(summary.central_domain_terms),
        incidental_terms=_clean_text_items(summary.incidental_terms),
        model_name=(summary.model_name or "").strip(),
        generated_at=summary.generated_at,
    )


def build_meeting_context_json_export(
    meeting,
    summary: MeetingSummary | None,
) -> dict[str, Any] | None:
    """JSON attachment payload for a viewable MeetingSummary (no provenance UUIDs)."""
    panel = meeting_context_panel_view(summary)
    if panel is None or summary is None:
        return None
    generated_at = ""
    if panel.generated_at is not None:
        generated_at = panel.generated_at.isoformat()
    return {
        "kind": "meeting_context",
        "meeting_id": str(meeting.id),
        "meeting_title": meeting.title or "",
        "sample_id": meeting.sample_id or "",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "summary_id": str(summary.id),
        "generated_at": generated_at,
        "model_name": panel.model_name,
        "prompt_version": (summary.prompt_version or "").strip(),
        "pipeline_version": (summary.pipeline_version or "").strip(),
        "summary_text": panel.summary_text,
        "purpose": panel.purpose,
        "workstreams": [
            {"name": item.name, "description": item.description}
            for item in panel.workstreams
        ],
        "decisions_or_outcomes": list(panel.decisions_or_outcomes),
        "central_domain_terms": list(panel.central_domain_terms),
        "incidental_terms": list(panel.incidental_terms),
    }


def meeting_summaries_prefetch() -> Prefetch:
    """Prefetch the current MeetingSummary row (one per meeting)."""
    return Prefetch("meeting_summaries")


def meeting_context_jobs_prefetch() -> Prefetch:
    """Prefetch recent MeetingSummaryRunJob rows newest-first."""
    return Prefetch(
        "meeting_summary_run_jobs",
        queryset=MeetingSummaryRunJob.objects.order_by("-created_at"),
    )


def _jobs_from_prefetch(meeting) -> list[MeetingSummaryRunJob]:
    cache = getattr(meeting, "_prefetched_objects_cache", None)
    if cache and "meeting_summary_run_jobs" in cache:
        return list(meeting.meeting_summary_run_jobs.all())
    return []


def resolve_meeting_summary(meeting) -> MeetingSummary | None:
    """Resolve the current MeetingSummary, preferring a prefetch cache."""
    cache = getattr(meeting, "_prefetched_objects_cache", None)
    if cache and "meeting_summaries" in cache:
        rows = list(meeting.meeting_summaries.all())
        return rows[0] if rows else None
    return current_meeting_summary(meeting)


def overlay_meeting_context_job_status(
    *,
    classification: str,
    active_job: MeetingSummaryRunJob | None,
    latest_job: MeetingSummaryRunJob | None,
) -> str:
    """Map stored classification + jobs to the UI status chip code."""
    stored_status = _CLASSIFICATION_STATUS.get(classification, "missing")
    if active_job is not None and active_job.status == MeetingSummaryRunJob.Status.QUEUED:
        return "queued"
    if active_job is not None and active_job.status == MeetingSummaryRunJob.Status.RUNNING:
        return "running"
    latest_failed = bool(
        latest_job is not None
        and latest_job.status == MeetingSummaryRunJob.Status.FAILED
    )
    if latest_failed and stored_status != "ready":
        return "error"
    return stored_status


def meeting_context_list_chip_class(status_code: str) -> str:
    return _LIST_CHIP_CLASSES.get(status_code, "ner-pend")


def build_meeting_context_list_chip(meeting) -> MeetingContextListChip:
    """List-row chip: stored MeetingSummary + jobs, without transcript re-hash."""
    active_job, latest_job = resolve_meeting_context_jobs(meeting)
    summary = resolve_meeting_summary(meeting)
    status_code = overlay_meeting_context_job_status(
        classification=classify_meeting_context_row_stored(summary),
        active_job=active_job,
        latest_job=latest_job,
    )
    return MeetingContextListChip(
        status_code=status_code,
        status_label=_status_label(status_code),
        chip_class=meeting_context_list_chip_class(status_code),
    )


def annotate_meeting_context_list_chip(meeting) -> MeetingContextListChip:
    """Attach ``meeting_context_chip`` on the meeting for the list template."""
    chip = build_meeting_context_list_chip(meeting)
    meeting.meeting_context_chip = chip
    return chip


def resolve_meeting_context_jobs(
    meeting,
) -> tuple[MeetingSummaryRunJob | None, MeetingSummaryRunJob | None]:
    """Resolve active and latest jobs, preferring a prefetch cache."""
    prefetched = _jobs_from_prefetch(meeting)
    if prefetched:
        active = next(
            (
                job
                for job in prefetched
                if job.status
                in {
                    MeetingSummaryRunJob.Status.QUEUED,
                    MeetingSummaryRunJob.Status.RUNNING,
                }
            ),
            None,
        )
        return active, prefetched[0]
    return (
        get_active_meeting_context_job_for_meeting(meeting),
        get_latest_meeting_context_job_for_meeting(meeting),
    )


def meeting_context_stage_label(stage: str | None) -> str:
    key = (stage or "").strip()
    if not key:
        return ""
    label = _STAGE_LABELS.get(key)
    if label is None:
        return key
    return str(label)


def meeting_context_stage_help(stage: str | None, *, queued: bool) -> str:
    key = (stage or "").strip()
    if queued and not key:
        return str(_QUEUED_STAGE_HELP)
    blurb = _STAGE_BLURBS.get(key)
    if blurb is None:
        return str(_QUEUED_STAGE_HELP) if queued else ""
    if queued and key == "export":
        return str(_QUEUED_STAGE_HELP)
    label = meeting_context_stage_label(key)
    return f"{label} — {blurb}."


def meeting_context_chunks_help(processed: int, total: int) -> str:
    if total <= 0:
        return ""
    return _(
        "%(processed)s/%(total)s is chunks processed / total. "
        "On Export the counter stays 0; during Map it counts up; "
        "after Map it usually stays still."
    ) % {"processed": processed, "total": total}


def meeting_context_pipeline_steps(
    stage: str | None, *, queued: bool
) -> tuple[MeetingContextPipelineStep, ...]:
    current = (stage or "").strip() or ("export" if queued else "")
    return tuple(
        MeetingContextPipelineStep(
            key=key,
            label=str(_STAGE_LABELS[key]),
            blurb=str(_STAGE_BLURBS[key]),
            is_current=key == current,
        )
        for key in _STAGE_ORDER
    )


def _job_stage(job: MeetingSummaryRunJob | None) -> str:
    if job is None:
        return ""
    meta = job.metadata if isinstance(job.metadata, dict) else {}
    return str(meta.get("stage") or "").strip()


def _status_label(status_code: str) -> str:
    return {
        "missing": _("Missing"),
        "queued": _("Queued"),
        "running": _("Running"),
        "ready": _("Ready"),
        "stale": _("Stale"),
        "unembedded": _("No embedding"),
        "error": _("Error"),
    }.get(status_code, status_code)


def _action_for_status(*, status_code: str, latest_failed: bool) -> str:
    if latest_failed:
        return _("Retry")
    if status_code in {"ready", "stale", "unembedded"}:
        return _("Refresh context")
    return _("Generate context")


def _confirm_for_action(action_label: str) -> str:
    if action_label == _("Retry"):
        return str(MEETING_CONTEXT_CONFIRM_RETRY)
    if action_label == _("Refresh context"):
        return str(MEETING_CONTEXT_CONFIRM_REFRESH)
    return str(MEETING_CONTEXT_CONFIRM_GENERATE)


def build_meeting_context_ui(
    user,
    meeting,
    *,
    load_catalog: bool = True,
    include_summary: bool = True,
    catalog: MeetingContextModelCatalog | None = None,
) -> MeetingContextUiState:
    """Classify stored context, resolve jobs, and decide whether start is allowed."""
    can_edit = can_edit_meeting(user, meeting)
    turn_count = getattr(meeting, "turn_count", None)
    if turn_count is None:
        has_transcript = SpeakerTurn.objects.filter(meeting=meeting).exists()
    else:
        has_transcript = int(turn_count) > 0

    active_job, latest_job = resolve_meeting_context_jobs(meeting)
    pollable = bool(
        active_job is not None
        and active_job.status
        in {
            MeetingSummaryRunJob.Status.QUEUED,
            MeetingSummaryRunJob.Status.RUNNING,
        }
    )

    summary = None
    classification = "missing"
    if include_summary:
        summary = resolve_meeting_summary(meeting)
        export = export_meeting_context(meeting)
        classification = classify_meeting_context_row(
            summary,
            expected_transcript_hash=export.transcript_input_hash,
        )
    stored_status = _CLASSIFICATION_STATUS.get(classification, "missing")
    latest_failed = bool(
        latest_job is not None
        and latest_job.status == MeetingSummaryRunJob.Status.FAILED
    )
    status_code = overlay_meeting_context_job_status(
        classification=classification,
        active_job=active_job,
        latest_job=latest_job,
    )

    kill_reason = enqueue_block_reason(meeting)
    start_blocked_reason = ""
    if not has_transcript:
        start_blocked_reason = _("This meeting has no transcript to summarize.")
    elif kill_reason:
        start_blocked_reason = _("Meeting context is disabled for this project.")

    model_choices: tuple[str, ...] = ()
    model_default = ""
    models_error = ""
    show_start_button = bool(can_edit and not pollable)
    if show_start_button and load_catalog and not start_blocked_reason:
        loaded = catalog or load_meeting_context_model_catalog()
        model_choices = loaded.models
        model_default = loaded.default_model_id
        models_error = loaded.error
        if not model_choices:
            catalog_unreachable = bool(
                models_error and not models_error.startswith("No READY")
            )
            start_blocked_reason = (
                _("Loaded model list unavailable. Start is disabled.")
                if catalog_unreachable
                else _("No loaded models. Load a model in the local LLM server before starting.")
            )

    can_start = bool(show_start_button and not start_blocked_reason and model_choices)
    action_label = (
        _action_for_status(status_code=stored_status, latest_failed=latest_failed)
        if show_start_button
        else ""
    )
    job_error = ""
    if latest_failed and latest_job is not None and latest_job.error_message:
        job_error = sanitize_ner_error_message(latest_job.error_message)

    stage = _job_stage(active_job or (latest_job if pollable else None))
    queued = bool(
        active_job is not None and active_job.status == MeetingSummaryRunJob.Status.QUEUED
    )
    chunks_processed = int(getattr(active_job, "chunks_processed", 0) or 0)
    chunks_total = int(getattr(active_job, "chunks_total", 0) or 0)

    display_model = ""
    if summary is not None and (summary.model_name or "").strip():
        display_model = summary.model_name.strip()
    elif latest_job is not None:
        meta = latest_job.metadata if isinstance(latest_job.metadata, dict) else {}
        display_model = str(meta.get("model_id") or meta.get("requested_model_id") or "").strip()

    return MeetingContextUiState(
        status_code=status_code,
        status_label=_status_label(status_code),
        classification=classification,
        has_transcript=has_transcript,
        can_edit=can_edit,
        can_start=can_start,
        show_start_button=show_start_button,
        action_label=action_label,
        confirm_message=_confirm_for_action(action_label) if can_start else "",
        start_blocked_reason=start_blocked_reason if show_start_button else "",
        pollable=pollable,
        active_job=active_job,
        latest_job=latest_job,
        job_status=active_job.status if active_job else (
            latest_job.status if latest_job else ""
        ),
        job_status_label=(
            active_job.get_status_display()
            if active_job
            else (latest_job.get_status_display() if latest_job else "")
        ),
        job_error=job_error,
        stage=stage,
        stage_label=meeting_context_stage_label(stage),
        stage_help=meeting_context_stage_help(stage, queued=queued) if pollable else "",
        chunks_processed=chunks_processed,
        chunks_total=chunks_total,
        chunks_help=meeting_context_chunks_help(chunks_processed, chunks_total)
        if pollable
        else "",
        pipeline_steps=meeting_context_pipeline_steps(stage, queued=queued)
        if pollable
        else (),
        summary=summary,
        has_viewable_summary=is_viewable_meeting_summary(summary),
        generated_at=getattr(summary, "generated_at", None) if summary else None,
        model_name=display_model,
        model_choices=model_choices,
        model_default=model_default,
        models_error=models_error,
    )


def annotate_meeting_context_ui(user, meeting, **kwargs) -> MeetingContextUiState:
    """Attach ``meeting_context_ui`` on the meeting for templates/partials."""
    state = build_meeting_context_ui(user, meeting, **kwargs)
    meeting.meeting_context_ui = state
    return state


def flash_unseen_meeting_context_job_error(request, ui: MeetingContextUiState) -> None:
    """Show a finished failed job once in the meeting-context control strip."""
    if ui.pollable or not ui.job_error:
        return
    job = ui.latest_job
    if job is None or job.status != MeetingSummaryRunJob.Status.FAILED:
        return

    job_id = str(job.id)
    raw = request.session.get(MEETING_CONTEXT_SEEN_JOB_ERRORS_KEY) or []
    seen = [str(item) for item in raw] if isinstance(raw, list) else []
    if job_id in seen:
        return

    messages.error(
        request,
        f"{_('Last meeting context error')} — {ui.job_error}",
        extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
    )
    seen.append(job_id)
    request.session[MEETING_CONTEXT_SEEN_JOB_ERRORS_KEY] = seen[-_SEEN_JOB_ERROR_LIMIT:]
