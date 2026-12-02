"""UI helpers for Web Run NER / Retry / Rerun and Pipeline control-panel surfaces."""

from __future__ import annotations

from dataclasses import dataclass

from django.db.models import Prefetch
from django.urls import reverse
from django.utils.translation import gettext as _
from django.utils.translation import gettext_lazy as _lazy

from apps.analysis.models import MeetingAnalysisState, NerRunJob
from apps.analysis.ner_jobs import (
    get_active_ner_job_for_meeting,
    get_latest_ner_job_for_meeting,
)
from apps.analysis.services import sanitize_ner_error_message
from apps.projects.permissions import can_run_ner_action


def meeting_ner_status(meeting) -> str:
    state = getattr(meeting, "analysis_state", None)
    if state is None:
        return MeetingAnalysisState.NerStatus.PENDING
    return state.ner_status or MeetingAnalysisState.NerStatus.PENDING


def ner_action_label_for_status(status: str | None) -> str | None:
    """Return Run/Retry/Rerun label, or None when no submit action should show."""
    status = status or MeetingAnalysisState.NerStatus.PENDING
    if status == MeetingAnalysisState.NerStatus.RUNNING:
        return None
    if status == MeetingAnalysisState.NerStatus.ERROR:
        return _("Retry NER")
    if status in {
        MeetingAnalysisState.NerStatus.REVIEW,
        MeetingAnalysisState.NerStatus.DONE,
    }:
        return _("Rerun NER")
    return _("Run NER")


def live_ner_action_label_for_status(status: str | None) -> str | None:
    """Return live-job button label based on MeetingAnalysisState readiness."""
    status = status or MeetingAnalysisState.NerStatus.PENDING
    if status == MeetingAnalysisState.NerStatus.RUNNING:
        return None
    if status == MeetingAnalysisState.NerStatus.ERROR:
        return _("Retry live NER")
    if status in {
        MeetingAnalysisState.NerStatus.REVIEW,
        MeetingAnalysisState.NerStatus.DONE,
    }:
        return _("Rerun live NER")
    return _("Run live NER")


def live_ner_confirm_message_for_status(status: str | None) -> str:
    """Browser confirm copy before queueing a live NER job (cancel = no-op)."""
    status = status or MeetingAnalysisState.NerStatus.PENDING
    if status == MeetingAnalysisState.NerStatus.ERROR:
        return LIVE_NER_CONFIRM_RETRY
    if status in {
        MeetingAnalysisState.NerStatus.REVIEW,
        MeetingAnalysisState.NerStatus.DONE,
    }:
        return LIVE_NER_CONFIRM_RERUN
    return LIVE_NER_CONFIRM_RUN


LIVE_NER_RERUN_WARNING = _lazy(
    "Rerun supersedes active non-gold mentions; gold is preserved."
)
LIVE_NER_CONFIRM_RUN = _lazy(
    "Run live NER for this meeting? Click Cancel if this was accidental."
)
LIVE_NER_CONFIRM_RETRY = _lazy(
    "Retry live NER for this meeting? Click Cancel if this was accidental."
)
LIVE_NER_CONFIRM_RERUN = _lazy(
    "Rerun live NER for this meeting? This supersedes active non-gold "
    "mentions; gold is preserved. Click Cancel to abort."
)
# Flash messages with this tag render inside meeting-detail `.ner-ctrl` (right side).
NER_CTRL_MESSAGE_TAG = "ner-ctrl"


def _jobs_from_prefetch(meeting) -> list[NerRunJob]:
    cache = getattr(meeting, "_prefetched_objects_cache", None)
    if cache and "ner_run_jobs" in cache:
        return list(meeting.ner_run_jobs.all())
    return []


def resolve_meeting_ner_jobs(meeting) -> tuple[NerRunJob | None, NerRunJob | None]:
    """
    Resolve active and latest NerRunJob for a meeting.

    Prefers prefetched ``ner_run_jobs`` when present to avoid N+1 queries.
    """
    prefetched = _jobs_from_prefetch(meeting)
    if prefetched:
        active = next(
            (
                job
                for job in prefetched
                if job.status
                in {NerRunJob.Status.QUEUED, NerRunJob.Status.RUNNING}
            ),
            None,
        )
        latest = prefetched[0]
        return active, latest

    return (
        get_active_ner_job_for_meeting(meeting),
        get_latest_ner_job_for_meeting(meeting),
    )


def annotate_meeting_ner_actions(user, meeting) -> None:
    """Attach can_run_ner / ner_action_label / live job fields for templates."""
    status = meeting_ner_status(meeting)
    can_run = can_run_ner_action(user, meeting)
    active_job, latest_job = resolve_meeting_ner_jobs(meeting)
    has_active_job = active_job is not None
    analysis_running = status == MeetingAnalysisState.NerStatus.RUNNING

    meeting.can_run_ner = can_run
    meeting.ner_status_value = status
    meeting.ner_action_label = ner_action_label_for_status(status) if can_run else None
    meeting.active_ner_job = active_job
    meeting.latest_ner_job = latest_job
    meeting.has_active_ner_job = has_active_job
    meeting.live_ner_job_status = active_job.status if active_job else (
        latest_job.status if latest_job else ""
    )
    meeting.live_ner_job_status_label = (
        active_job.get_status_display()
        if active_job
        else (latest_job.get_status_display() if latest_job else "")
    )
    meeting.live_ner_action_label = (
        live_ner_action_label_for_status(status)
        if can_run and not has_active_job and not analysis_running
        else None
    )
    meeting.live_ner_confirm_message = (
        live_ner_confirm_message_for_status(status)
        if meeting.live_ner_action_label
        else ""
    )
    meeting.can_queue_live_ner = bool(meeting.live_ner_action_label)
    meeting.show_live_ner_button = bool(meeting.live_ner_action_label)
    meeting.ner_job_pollable = bool(
        active_job is not None
        and active_job.status
        in {NerRunJob.Status.QUEUED, NerRunJob.Status.RUNNING}
    )
    meeting.live_ner_rerun_warning = (
        LIVE_NER_RERUN_WARNING
        if meeting.live_ner_action_label
        and status
        in {
            MeetingAnalysisState.NerStatus.REVIEW,
            MeetingAnalysisState.NerStatus.DONE,
        }
        else ""
    )
    meeting.live_ner_job_error = ""
    if (
        latest_job is not None
        and latest_job.status == NerRunJob.Status.FAILED
        and latest_job.error_message
    ):
        meeting.live_ner_job_error = sanitize_ner_error_message(
            latest_job.error_message
        )


@dataclass(frozen=True)
class PipelineNextStep:
    kind: str
    label: str
    note: str
    url: str | None = None


def _safe_pipeline_error(meeting) -> tuple[str, str]:
    state = getattr(meeting, "analysis_state", None)
    if state is None:
        return "", ""
    return (state.error_code or "").strip(), (state.error_message or "").strip()


def pipeline_next_step_for_meeting(user, meeting) -> PipelineNextStep:
    """
    Derive one primary next step for a Pipeline row.

    Expects readiness / permission annotations already attached when available:
    can_review, ml_review_ready, ml_export_ready, can_run_ner, ner_status_value,
    has_active_ner_job, active_ner_job. ASR fields (has_transcript, active_asr_job,
    can_run_asr, …) take priority when transcript is missing or ASR is active.
    """
    from apps.meetings.asr_ui import (
        annotate_meeting_asr_actions,
        meeting_has_audio,
        meeting_has_transcript,
    )
    from apps.meetings.models import AsrRunJob
    from apps.projects.permissions import can_edit_meeting

    if not hasattr(meeting, "active_asr_job") or not hasattr(meeting, "has_transcript"):
        annotate_meeting_asr_actions(user, meeting)

    has_transcript = bool(
        getattr(meeting, "has_transcript", meeting_has_transcript(meeting))
    )
    can_run_asr = bool(
        getattr(meeting, "can_run_asr", can_edit_meeting(user, meeting))
    )
    active_asr_job = getattr(meeting, "active_asr_job", None)
    latest_asr_job = getattr(meeting, "latest_asr_job", None)
    has_audio = bool(getattr(meeting, "has_audio", meeting_has_audio(meeting)))
    asr_detail = f"{reverse('meetings:detail', args=[meeting.id])}#asr-ctrl"
    upload_url = reverse("core:upload_meeting")

    if active_asr_job is not None:
        if active_asr_job.status == AsrRunJob.Status.QUEUED:
            return PipelineNextStep(
                kind="asr_queued",
                label=_("ASR queued"),
                note=_("The background worker will run this ASR job. Status updates automatically."),
                url=asr_detail,
            )
        return PipelineNextStep(
            kind="asr_running",
            label=_("ASR is running"),
            note=_("The background worker is running ASR. Status updates automatically."),
            url=asr_detail,
        )

    if not has_transcript:
        if (
            latest_asr_job is not None
            and latest_asr_job.status == AsrRunJob.Status.FAILED
            and can_run_asr
        ):
            note = (getattr(meeting, "asr_job_error", None) or "").strip() or (
                latest_asr_job.error_message or _("Last ASR attempt failed.")
            )
            return PipelineNextStep(
                kind="asr_retry",
                label=_("Retry ASR"),
                note=note,
                url=asr_detail,
            )
        if can_run_asr and has_audio:
            return PipelineNextStep(
                kind="asr_run",
                label=_("Run ASR"),
                note=_("Open the meeting ASR panel to queue ASR."),
                url=asr_detail,
            )
        if can_run_asr and not has_audio:
            return PipelineNextStep(
                kind="asr_blocked",
                label=_("Upload audio first"),
                note=_("This meeting has no audio file for ASR."),
                url=upload_url,
            )
        return PipelineNextStep(
            kind="asr_blocked",
            label=_("Waiting for ASR"),
            note=_("An editor must run ASR before transcript and NER are available."),
        )

    status = getattr(meeting, "ner_status_value", None) or meeting_ner_status(meeting)
    can_run = bool(getattr(meeting, "can_run_ner", can_run_ner_action(user, meeting)))
    can_review = bool(getattr(meeting, "can_review", False))
    ml_review_ready = bool(getattr(meeting, "ml_review_ready", False))
    ml_export_ready = bool(getattr(meeting, "ml_export_ready", False))
    has_active_job = bool(getattr(meeting, "has_active_ner_job", False))
    active_job = getattr(meeting, "active_ner_job", None)
    error_code, error_message = _safe_pipeline_error(meeting)
    detail_url = reverse("meetings:detail", args=[meeting.id])

    if has_active_job and active_job is not None:
        if active_job.status == NerRunJob.Status.QUEUED:
            return PipelineNextStep(
                kind="queued",
                label=_("Live NER queued"),
                note=_("The background worker will run this live NER job. Status updates automatically."),
                url=f"{detail_url}#ner-ctrl",
            )
        return PipelineNextStep(
            kind="running",
            label=_("Live NER is running"),
            note=_("The background worker is running live NER. Status updates automatically."),
            url=f"{detail_url}#ner-ctrl",
        )

    if status == MeetingAnalysisState.NerStatus.RUNNING:
        return PipelineNextStep(
            kind="running",
            label=_("NER is running"),
            note=_("Wait for the current NER run to finish."),
        )

    if status == MeetingAnalysisState.NerStatus.ERROR:
        note = error_message or _("Last NER attempt failed.")
        if error_code and error_message:
            note = f"{error_code}: {error_message}"
        elif error_code and not error_message:
            note = error_code
        if can_run:
            return PipelineNextStep(
                kind="retry",
                label=_("Retry live NER"),
                note=note,
            )
        return PipelineNextStep(
            kind="blocked",
            label=_("NER failed"),
            note=note,
        )

    if status == MeetingAnalysisState.NerStatus.PENDING:
        if can_run:
            return PipelineNextStep(
                kind="run",
                label=_("Run live NER"),
                note=_("Open the meeting NER panel to queue live NER."),
            )
        return PipelineNextStep(
            kind="blocked",
            label=_("Waiting for NER"),
            note=_("An editor must run NER before review or export."),
        )

    if status == MeetingAnalysisState.NerStatus.REVIEW or ml_review_ready:
        if can_review and ml_review_ready:
            return PipelineNextStep(
                kind="review",
                label=_("Review mentions"),
                note=_("Mentions need human review before this meeting is done."),
                url=f"{reverse('analysis:review_queue')}?meeting={meeting.id}",
            )
        return PipelineNextStep(
            kind="blocked",
            label=_("Waiting for review"),
            note=_("A reviewer must adjudicate pending mentions."),
        )

    if ml_export_ready or status == MeetingAnalysisState.NerStatus.DONE:
        if ml_export_ready:
            return PipelineNextStep(
                kind="export",
                label=_("Export entities"),
                note=_("ML results are ready; export non-rejected mentions."),
                url=(
                    f"{reverse('meetings:export', args=[meeting.id])}"
                    "?format=jsonl&scope=non_rejected"
                ),
            )
        return PipelineNextStep(
            kind="view",
            label=_("Open meeting"),
            note=_("Inspect meeting results on the detail page."),
            url=detail_url,
        )

    return PipelineNextStep(
        kind="view",
        label=_("Open meeting"),
        note=_("Inspect meeting status and results."),
        url=detail_url,
    )


def annotate_pipeline_next_step(user, meeting) -> None:
    """Attach Pipeline control-panel next-step fields for templates."""
    from apps.meetings.asr_ui import (
        annotate_meeting_asr_actions,
        suppress_ner_ctas_without_transcript,
    )

    if not hasattr(meeting, "active_asr_job") or not hasattr(meeting, "has_transcript"):
        annotate_meeting_asr_actions(user, meeting)
    if not hasattr(meeting, "can_run_ner") or not hasattr(meeting, "active_ner_job"):
        annotate_meeting_ner_actions(user, meeting)
    suppress_ner_ctas_without_transcript(meeting)

    step = pipeline_next_step_for_meeting(user, meeting)
    error_code, error_message = _safe_pipeline_error(meeting)

    meeting.pipeline_next_step_kind = step.kind
    meeting.pipeline_next_step_label = step.label
    meeting.pipeline_next_step_note = step.note
    meeting.pipeline_next_step_url = step.url
    meeting.pipeline_error_code = error_code
    meeting.pipeline_error_message = error_message
    if not hasattr(meeting, "live_ner_rerun_warning"):
        meeting.live_ner_rerun_warning = (
            LIVE_NER_RERUN_WARNING
            if meeting.live_ner_action_label
            and meeting.ner_status_value
            in {
                MeetingAnalysisState.NerStatus.REVIEW,
                MeetingAnalysisState.NerStatus.DONE,
            }
            else ""
        )
    if not hasattr(meeting, "live_ner_confirm_message"):
        meeting.live_ner_confirm_message = (
            live_ner_confirm_message_for_status(meeting.ner_status_value)
            if meeting.live_ner_action_label
            else ""
        )


def ner_run_jobs_prefetch() -> Prefetch:
    """Prefetch recent NerRunJob rows newest-first for Pipeline annotations."""
    return Prefetch(
        "ner_run_jobs",
        queryset=NerRunJob.objects.order_by("-created_at"),
    )
