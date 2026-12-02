from urllib.parse import urlencode

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.db import transaction
from django.db.models import Count, Q, Prefetch
from django.http import (
    Http404,
    HttpResponse,
    HttpResponseBadRequest,
    HttpResponseNotAllowed,
    JsonResponse,
)
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils.http import url_has_allowed_host_and_scheme
from django.utils.translation import gettext as _
from django.utils.translation import ngettext
import json
from uuid import UUID

from apps.analysis.forms import NerPredictionRunForm
from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    EntityMentionEvent,
    EntitySummary,
    MeetingAnalysisState,
)
from apps.analysis.ner_jobs import (
    create_queued_ner_job_for_meeting,
    set_queued_ner_job_model_id,
)
from apps.analysis.ner_models import normalize_requested_model_id
from apps.analysis.entity_summary_jobs import (
    create_queued_entity_summary_job_for_meeting,
    get_active_entity_summary_job_for_meeting,
    set_queued_job_model_id as set_queued_entity_summary_job_model_id,
)
from apps.analysis.meeting_context_jobs import (
    MeetingContextEnqueueDisabled,
    create_queued_meeting_context_job_for_meeting,
    enqueue_block_reason,
    set_queued_job_model_id as set_queued_meeting_context_job_model_id,
)
from apps.analysis.meeting_context_models import (
    load_meeting_context_model_catalog,
    meeting_context_model_is_ready,
)
from apps.analysis.meeting_context_apply import (
    current_meeting_summary,
    delete_meeting_context,
)
from apps.analysis.meeting_context_ui import (
    MEETING_CONTEXT_CTRL_MESSAGE_TAG,
    annotate_meeting_context_ui,
    build_meeting_context_json_export,
    meeting_context_jobs_prefetch,
    meeting_context_panel_view,
)
from apps.analysis.entity_summary_export import normalize_entity_summary_categories
from apps.analysis.entity_summary_report import (
    build_entity_summary_json_export,
    ui_report_from_audit as entity_summary_ui_report_from_audit,
    with_live_entity_summary_items,
)
from apps.analysis.ner_runner import (
    NerRunAlreadyRunningError,
    NerRunError,
    run_ner_predictions_for_meeting,
)
from apps.analysis.ner_ui import (
    NER_CTRL_MESSAGE_TAG,
    annotate_meeting_ner_actions,
    annotate_pipeline_next_step,
    ner_run_jobs_prefetch,
)
from apps.meetings.asr_ui import asr_run_jobs_prefetch
from apps.core.i18n import category_chip
from apps.core.job_status import maybe_hx_refresh
from apps.analysis.services import (
    build_review_hygiene_stats,
    exclude_rejected_mentions,
    get_or_create_analysis_state,
    is_meeting_ml_export_ready,
    is_meeting_ready_for_review,
    list_ner_run_history,
    mark_analytics_stale_if_needed,
    recompute_meeting_ner_status,
    run_prune_superseded_ner_history,
)
from apps.meetings.models import Meeting
from apps.diarization.models import SpeakerTurn
from apps.projects.models import Project
from apps.projects.permissions import (
    accessible_project_filter,
    can_cleanup_orphan_entities,
    can_edit_meeting,
    can_overwrite_ner_for_meeting,
    can_review_meeting,
    can_run_ner_action,
    get_accessible_meetings,
    managed_project_ids,
)

_REVIEW_FILTER_KEYS = (
    "scope",
    "project",
    "meeting",
    "status",
    "category",
    "pipeline_version",
    "max_confidence",
)
_DEFAULT_MAX_CONFIDENCE = "1"


def _parse_uuid_filter(raw) -> str:
    if not raw:
        return ""
    try:
        return str(UUID(str(raw)))
    except (TypeError, ValueError, AttributeError):
        return ""


def _parse_max_confidence(raw) -> tuple[str, float]:
    if raw is None or raw == "":
        return _DEFAULT_MAX_CONFIDENCE, 1.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return _DEFAULT_MAX_CONFIDENCE, 1.0
    value = max(0.0, min(1.0, value))
    if value == 1.0:
        return _DEFAULT_MAX_CONFIDENCE, 1.0
    if value == 0.0:
        return "0", 0.0
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return text, value


def _review_filter_params(data=None, **overrides):
    data = data or {}
    params = {}
    for key in _REVIEW_FILTER_KEYS:
        value = overrides[key] if key in overrides else data.get(key)
        if not value:
            continue
        if key == "max_confidence":
            text, conf_val = _parse_max_confidence(value)
            if conf_val >= 1.0:
                continue
            params[key] = text
            continue
        params[key] = value
    return params


def _review_filter_qs(data=None, **overrides):
    return urlencode(_review_filter_params(data, **overrides))


def _safe_redirect_target(request, fallback: str) -> str:
    candidate = (request.POST.get("next") or "").strip()
    if candidate and url_has_allowed_host_and_scheme(
        candidate,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        return candidate
    return fallback


def _attach_pipeline_meeting_counts(meetings):
    """Attach review/turn counts without JOINing mentions×turns in one query."""
    meeting_ids = [meeting.id for meeting in meetings]
    if not meeting_ids:
        return

    review_rows = dict(
        EntityMention.objects.filter(
            meeting_id__in=meeting_ids,
            needs_human_review=True,
        )
        .values("meeting_id")
        .annotate(review_count=Count("id"))
        .values_list("meeting_id", "review_count")
    )
    turn_rows = dict(
        SpeakerTurn.objects.filter(meeting_id__in=meeting_ids)
        .values("meeting_id")
        .annotate(turn_count=Count("id"))
        .values_list("meeting_id", "turn_count")
    )
    for meeting in meetings:
        meeting.review_count = review_rows.get(meeting.id, 0)
        meeting.turn_count = turn_rows.get(meeting.id, 0)


def _annotate_pipeline_meeting(user, meeting) -> None:
    meeting.can_review = can_review_meeting(user, meeting)
    meeting.ml_review_ready = is_meeting_ready_for_review(meeting)
    meeting.ml_export_ready = is_meeting_ml_export_ready(meeting)
    annotate_meeting_ner_actions(user, meeting)
    annotate_pipeline_next_step(user, meeting)


def _pipeline_meeting_pollable(meeting) -> bool:
    return bool(
        getattr(meeting, "asr_job_pollable", False)
        or getattr(meeting, "ner_job_pollable", False)
    )


@login_required
def pipeline_status(request):
    meetings_qs = (
        get_accessible_meetings(request.user)
        .select_related("project", "analysis_state")
        .prefetch_related(ner_run_jobs_prefetch(), asr_run_jobs_prefetch())
    )

    status_filter = request.GET.get("status", "")
    query = request.GET.get("q", "").strip()
    project_id = request.GET.get("project", "")

    accessible_projects = (
        Project.objects.filter(id__in=meetings_qs.values("project_id"))
        .order_by("name")
        .distinct()
    )

    if status_filter in {choice.value for choice in MeetingAnalysisState.NerStatus}:
        if status_filter == MeetingAnalysisState.NerStatus.PENDING:
            meetings_qs = meetings_qs.filter(
                Q(analysis_state__ner_status=MeetingAnalysisState.NerStatus.PENDING)
                | Q(analysis_state__isnull=True)
            )
        else:
            meetings_qs = meetings_qs.filter(analysis_state__ner_status=status_filter)
    if query:
        meetings_qs = meetings_qs.filter(
            Q(title__icontains=query) | Q(sample_id__icontains=query)
        )
    if project_id:
        meetings_qs = meetings_qs.filter(project_id=project_id)

    meetings_qs = meetings_qs.order_by("-analysis_state__updated_at", "-created_at")

    base_for_counts = get_accessible_meetings(request.user)
    status_counts = {
        choice.value: 0 for choice in MeetingAnalysisState.NerStatus
    }
    for row in base_for_counts.values("analysis_state__ner_status").annotate(
        total=Count("id")
    ):
        status = row["analysis_state__ner_status"] or MeetingAnalysisState.NerStatus.PENDING
        status_counts[status] = row["total"]

    meetings = list(meetings_qs)
    _attach_pipeline_meeting_counts(meetings)
    for meeting in meetings:
        _annotate_pipeline_meeting(request.user, meeting)

    return render(
        request,
        "analysis/pipeline.html",
        {
            "meetings": meetings,
            "status_counts": status_counts,
            "status_filter": status_filter,
            "query": query,
            "project_id": project_id,
            "projects": accessible_projects,
            "statuses": MeetingAnalysisState.NerStatus.choices,
        },
    )


@login_required
def pipeline_meeting_status(request, meeting_id):
    meeting = get_object_or_404(
        get_accessible_meetings(request.user)
        .select_related("project", "analysis_state")
        .prefetch_related(ner_run_jobs_prefetch(), asr_run_jobs_prefetch()),
        id=meeting_id,
    )
    _attach_pipeline_meeting_counts([meeting])
    _annotate_pipeline_meeting(request.user, meeting)
    response = render(
        request,
        "analysis/partials/pipeline_meeting_job_status.html",
        {"meeting": meeting},
    )
    return maybe_hx_refresh(
        request,
        response,
        pollable=_pipeline_meeting_pollable(meeting),
    )


@login_required
def run_meeting_ner(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    if not can_run_ner_action(request.user, meeting):
        raise PermissionDenied
    if not can_overwrite_ner_for_meeting(request.user, meeting):
        raise PermissionDenied

    fallback = reverse("analysis:pipeline")
    redirect_to = _safe_redirect_target(request, fallback)
    form = NerPredictionRunForm(request.POST, request.FILES)
    if not form.is_valid():
        for field, errors in form.errors.items():
            label = _("form") if field == "__all__" else field
            for error in errors:
                messages.error(
                    request,
                    _("NER run: {label}: {error}").format(label=label, error=error),
                    extra_tags=NER_CTRL_MESSAGE_TAG,
                )
        return redirect(redirect_to)

    try:
        result = run_ner_predictions_for_meeting(
            meeting,
            form.predictions,
            pipeline_version=form.cleaned_data["pipeline_version"],
            review_threshold=form.cleaned_data["review_threshold"],
            allow_unknown_categories=bool(
                form.cleaned_data.get("allow_unknown_categories")
            ),
            source="web",
        )
    except NerRunAlreadyRunningError as exc:
        messages.error(request, str(exc), extra_tags=NER_CTRL_MESSAGE_TAG)
        return redirect(redirect_to)
    except NerRunError as exc:
        messages.error(
            request,
            _("NER run failed: {exc}").format(exc=exc),
            extra_tags=NER_CTRL_MESSAGE_TAG,
        )
        return redirect(redirect_to)

    meeting.analysis_state.refresh_from_db()
    status_label = meeting.analysis_state.get_ner_status_display()
    messages.success(
        request,
        (
            _("NER import complete for {title}: {count} mentions created. Status: {status}.").format(
                title=result.meeting.title,
                count=result.mentions_created,
                status=status_label,
            ),
        ),
        extra_tags=NER_CTRL_MESSAGE_TAG,
    )
    return redirect(redirect_to)


@login_required
def start_live_meeting_ner(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    if not can_run_ner_action(request.user, meeting):
        raise PermissionDenied

    fallback = reverse("analysis:pipeline")
    redirect_to = _safe_redirect_target(request, fallback)
    requested_model_id = normalize_requested_model_id(request.POST.get("model_id"))
    if requested_model_id is None:
        messages.error(
            request,
            _("Select a loaded model before starting live NER."),
            extra_tags=NER_CTRL_MESSAGE_TAG,
        )
        return redirect(redirect_to)

    job, created = create_queued_ner_job_for_meeting(
        meeting,
        requested_by=request.user,
    )
    if created:
        set_queued_ner_job_model_id(job, requested_model_id)
        messages.success(
            request,
            _("Live NER job queued for {title}. The background worker will run it.").format(
                title=meeting.title
            ),
            extra_tags=NER_CTRL_MESSAGE_TAG,
        )
    else:
        status_label = job.get_status_display().lower()
        messages.info(
            request,
            _("Live NER is already {status} for this meeting.").format(status=status_label),
            extra_tags=NER_CTRL_MESSAGE_TAG,
        )
    return redirect(redirect_to)


@login_required
def meeting_ner_status(request, meeting_id):
    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    annotate_meeting_ner_actions(request.user, meeting)
    response = render(
        request,
        "analysis/partials/ner_job_status.html",
        {"meeting": meeting},
    )
    return maybe_hx_refresh(
        request,
        response,
        pollable=bool(getattr(meeting, "ner_job_pollable", False)),
    )


@login_required
def start_entity_summary_job(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    redirect_to = reverse("meetings:detail", args=[meeting.id])
    categories = normalize_entity_summary_categories(request.POST.getlist("category"))
    if not categories:
        messages.error(
            request,
            _("Select at least one entity category to summarize."),
        )
        return redirect(redirect_to)

    job, created = create_queued_entity_summary_job_for_meeting(
        meeting,
        requested_by=request.user,
        categories=categories,
    )
    if created:
        set_queued_entity_summary_job_model_id(job, request.POST.get("model_id"))
        messages.success(
            request,
            _("Entity summary job queued for {title}. The background worker will run it.").format(
                title=meeting.title
            ),
        )
    else:
        status_label = job.get_status_display().lower()
        messages.info(
            request,
            _("Entity summary is already {status} for this meeting.").format(status=status_label),
        )
    return redirect(redirect_to)


@login_required
def meeting_entity_summary_status(request, meeting_id):
    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    active_entity_summary_job = get_active_entity_summary_job_for_meeting(meeting)
    pollable = bool(
        active_entity_summary_job is not None
        and active_entity_summary_job.status
        in {
            active_entity_summary_job.Status.QUEUED,
            active_entity_summary_job.Status.RUNNING,
        }
    )
    response = render(
        request,
        "analysis/partials/entity_summary_job_status.html",
        {
            "meeting": meeting,
            "active_entity_summary_job": active_entity_summary_job,
            "entity_summary_job_pollable": pollable,
            "entity_summary_job_categories": _entity_summary_job_category_chips(
                active_entity_summary_job
            ),
        },
    )
    return maybe_hx_refresh(request, response, pollable=pollable)


@login_required
def start_meeting_context_job(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    redirect_to = (
        reverse("meetings:detail", args=[meeting.id]) + "#meeting-context-ctrl"
    )
    if not SpeakerTurn.objects.filter(meeting=meeting).exists():
        messages.error(
            request,
            _("This meeting has no transcript to summarize."),
            extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
        )
        return redirect(redirect_to)

    blocked = enqueue_block_reason(meeting)
    if blocked:
        messages.error(
            request,
            _("Meeting context is disabled for this project."),
            extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
        )
        return redirect(redirect_to)

    requested_model_id = normalize_requested_model_id(request.POST.get("model_id"))
    catalog = load_meeting_context_model_catalog()
    if not meeting_context_model_is_ready(requested_model_id, catalog=catalog):
        messages.error(
            request,
            _("Select a loaded model before generating meeting context."),
            extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
        )
        return redirect(redirect_to)

    try:
        job, created = create_queued_meeting_context_job_for_meeting(
            meeting,
            requested_by=request.user,
            metadata={"reason": "web_start"},
        )
    except MeetingContextEnqueueDisabled:
        messages.error(
            request,
            _("Meeting context is disabled for this project."),
            extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
        )
        return redirect(redirect_to)

    if created:
        set_queued_meeting_context_job_model_id(job, requested_model_id)
        messages.success(
            request,
            _("Meeting context job queued for {title}. The background worker will run it.").format(
                title=meeting.title
            ),
            extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
        )
    else:
        status_label = job.get_status_display().lower()
        messages.info(
            request,
            _("Meeting context is already {status} for this meeting.").format(
                status=status_label
            ),
            extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
        )
    return redirect(redirect_to)


@login_required
def meeting_context_job_status(request, meeting_id):
    meeting = get_object_or_404(
        get_accessible_meetings(request.user)
        .select_related("project", "analysis_state")
        .prefetch_related(meeting_context_jobs_prefetch()),
        id=meeting_id,
    )
    annotate_meeting_context_ui(
        request.user,
        meeting,
        load_catalog=False,
        include_summary=False,
    )
    ui = meeting.meeting_context_ui
    response = render(
        request,
        "analysis/partials/meeting_context_job_status.html",
        {
            "meeting": meeting,
            "meeting_context_ui": ui,
            "status_chip_oob": True,
        },
    )
    return maybe_hx_refresh(request, response, pollable=ui.pollable)


@login_required
def meeting_context_panel(request, meeting_id):
    """Popup partial: stored MeetingSummary for this meeting."""
    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project"),
        id=meeting_id,
    )
    panel = meeting_context_panel_view(current_meeting_summary(meeting))
    return render(
        request,
        "analysis/partials/meeting_context_panel.html",
        {
            "meeting": meeting,
            "panel": panel,
            "can_delete_meeting_context": bool(
                panel is not None and can_edit_meeting(request.user, meeting)
            ),
        },
    )


@login_required
def delete_meeting_context_view(request, meeting_id):
    """POST: delete the stored MeetingSummary for this meeting."""
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project"),
        id=meeting_id,
    )
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    redirect_to = (
        reverse("meetings:detail", args=[meeting.id]) + "#meeting-context-ctrl"
    )
    result = delete_meeting_context(meeting)
    if result.deleted:
        messages.success(
            request,
            _("Meeting context deleted."),
            extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
        )
    else:
        messages.info(
            request,
            _("No meeting context to delete."),
            extra_tags=MEETING_CONTEXT_CTRL_MESSAGE_TAG,
        )
    return redirect(redirect_to)


@login_required
def export_meeting_context_json(request, meeting_id):
    """GET: download stored MeetingSummary as a JSON attachment."""
    if request.method != "GET":
        return HttpResponseNotAllowed(["GET"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project"),
        id=meeting_id,
    )
    payload = build_meeting_context_json_export(
        meeting, current_meeting_summary(meeting)
    )
    if payload is None:
        raise Http404()
    filename = f"{meeting.sample_id or meeting.id}-meeting-context.json"
    response = HttpResponse(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        content_type="application/json; charset=utf-8",
    )
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


def _entity_summary_job_category_chips(job) -> list[dict]:
    if job is None:
        return []
    raw_job_cats = (job.metadata or {}).get("categories") or []
    categories: list[dict] = []
    if not isinstance(raw_job_cats, list):
        return categories
    for cat in raw_job_cats:
        info = category_chip(str(cat))
        try:
            display = EntityCategory(str(cat)).label
        except ValueError:
            display = str(cat)
        categories.append(
            {
                "category": str(cat),
                "label": info["label"],
                "display": display,
            }
        )
    return categories


def _refresh_entity_summary_report_metadata(meeting) -> dict:
    """Rebuild stored ui_report from live rows and update summaries count."""
    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {})}
    audit = metadata.get("entity_summary")
    report = None
    if isinstance(audit, dict):
        report = entity_summary_ui_report_from_audit(audit)
        report = with_live_entity_summary_items(meeting, report)
        if report is not None:
            audit = {**audit, "ui_report": report}
            metadata["entity_summary"] = audit
    remaining = EntitySummary.objects.filter(meeting=meeting).count()
    metadata["entity_summaries_count"] = remaining
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])

    if report is None:
        report = with_live_entity_summary_items(
            meeting,
            {
                "kind": "entity_summary",
                "created": 0,
                "triple_count": 0,
                "model_id": "",
                "items": [],
            },
        )
    return {
        **(report or {}),
        "delete_url": reverse(
            "analysis:delete_entity_summaries",
            args=[meeting.id],
        ),
    }


@login_required
def delete_entity_summaries(request, meeting_id):
    """POST JSON: delete selected EntitySummary rows for a meeting."""
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    raw_ids: list = []
    content_type = (request.content_type or "").split(";")[0].strip().lower()
    if content_type == "application/json":
        try:
            payload = json.loads(request.body.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JsonResponse({"ok": False, "error": _("Invalid JSON.")}, status=400)
        if not isinstance(payload, dict):
            return JsonResponse({"ok": False, "error": _("Invalid payload.")}, status=400)
        raw_ids = payload.get("summary_ids") or []
    else:
        raw_ids = request.POST.getlist("summary_ids")

    if not isinstance(raw_ids, list):
        return JsonResponse({"ok": False, "error": _("summary_ids must be a list.")}, status=400)

    summary_ids: list[UUID] = []
    for raw in raw_ids:
        try:
            summary_ids.append(UUID(str(raw)))
        except (TypeError, ValueError, AttributeError):
            continue

    if not summary_ids:
        return JsonResponse(
            {"ok": False, "error": _("No valid summaries selected.")},
            status=400,
        )

    with transaction.atomic():
        matched_ids = list(
            EntitySummary.objects.filter(
                meeting=meeting,
                id__in=summary_ids,
            ).values_list("id", flat=True)
        )
        deleted = len(matched_ids)
        if matched_ids:
            EntitySummary.objects.filter(id__in=matched_ids).delete()
        report = _refresh_entity_summary_report_metadata(meeting)

    return JsonResponse({"ok": True, "deleted": deleted, "report": report})


@login_required
def delete_entity_summaries_by_category(request, meeting_id):
    """POST form: delete EntitySummary rows whose entity is in selected categories."""
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    redirect_to = reverse("meetings:detail", args=[meeting.id])
    categories = normalize_entity_summary_categories(request.POST.getlist("category"))
    if not categories:
        messages.error(
            request,
            _("Select at least one entity category to delete from summaries."),
        )
        return redirect(redirect_to)

    with transaction.atomic():
        qs = EntitySummary.objects.filter(
            meeting=meeting,
            entity__category__in=list(categories),
        )
        deleted = qs.count()
        if deleted:
            qs.delete()
        _refresh_entity_summary_report_metadata(meeting)

    labels = ", ".join(categories)
    if deleted:
        messages.success(
            request,
            ngettext(
                "Deleted {count} entity summary for categories: {labels}.",
                "Deleted {count} entity summaries for categories: {labels}.",
                deleted,
            ).format(count=deleted, labels=labels),
        )
    else:
        messages.info(
            request,
            _("No entity summaries found for categories: {labels}.").format(labels=labels),
        )
    return redirect(redirect_to)


@login_required
def export_entity_summaries(request, meeting_id):
    """GET: download live EntitySummary report as a JSON attachment."""
    if request.method != "GET":
        return HttpResponseNotAllowed(["GET"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project", "analysis_state"),
        id=meeting_id,
    )
    payload = build_entity_summary_json_export(meeting)
    filename = f"{meeting.sample_id or meeting.id}-entity-summaries.json"
    response = HttpResponse(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        content_type="application/json; charset=utf-8",
    )
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


@login_required
def review_queue(request):
    accessible_meetings = get_accessible_meetings(request.user)
    mentions = EntityMention.objects.select_related(
        "meeting",
        "meeting__project",
        "meeting_speaker",
        "meeting_speaker__speaker",
        "speaker_turn",
        "entity",
    ).filter(
        meeting__in=accessible_meetings,
    ).order_by("meeting__title", "speaker_turn__start_s", "mention_text")

    scope = request.GET.get("scope", "review")
    if scope not in {"review", "all"}:
        scope = "review"
    status = request.GET.get("status", "")
    if status not in EntityMention.AdjudicationStatus.values:
        status = ""
    category = request.GET.get("category", "")
    if category not in EntityCategory.values:
        category = ""
    pipeline_version = request.GET.get("pipeline_version", "")
    project_id = _parse_uuid_filter(request.GET.get("project"))
    meeting_id = _parse_uuid_filter(request.GET.get("meeting"))
    max_confidence, max_confidence_value = _parse_max_confidence(
        request.GET.get("max_confidence")
    )

    projects = (
        Project.objects.filter(id__in=accessible_meetings.values("project_id"))
        .order_by("name")
        .distinct()
    )
    meetings_for_filter = accessible_meetings.only("id", "title").order_by("title")
    if project_id:
        if not projects.filter(id=project_id).exists():
            project_id = ""
        else:
            mentions = mentions.filter(meeting__project_id=project_id)
            meetings_for_filter = meetings_for_filter.filter(project_id=project_id)

    if scope == "review":
        mentions = mentions.filter(needs_human_review=True)
    if status:
        mentions = mentions.filter(adjudication_status=status)
    if category:
        mentions = mentions.filter(category=category)
    if pipeline_version:
        mentions = mentions.filter(pipeline_version=pipeline_version)
    selected_meeting = None
    if meeting_id:
        selected_meeting = meetings_for_filter.filter(id=meeting_id).first()
        if selected_meeting is None:
            meeting_id = ""
        else:
            mentions = mentions.filter(meeting_id=meeting_id)
    if max_confidence_value < 1.0:
        mentions = mentions.filter(confidence__lte=max_confidence_value)

    filters = {
        "scope": scope,
        "project": project_id,
        "meeting": meeting_id,
        "status": status,
        "category": category,
        "pipeline_version": pipeline_version,
        "max_confidence": max_confidence,
    }

    pipeline_versions = (
        EntityMention.objects.filter(
            meeting__in=accessible_meetings,
        )
        .exclude(pipeline_version="")
        .values_list("pipeline_version", flat=True)
        .distinct()
        .order_by("pipeline_version")
    )

    # Add color info to each mention for the UI
    from apps.meetings.views import _get_cat_info
    mention_list = list(mentions)
    for m in mention_list:
        m.cat_info = _get_cat_info(m.category)
        m.can_review = can_review_meeting(request.user, m.meeting)

    can_prune = can_cleanup_orphan_entities(request.user)
    hygiene_stats = build_review_hygiene_stats(
        accessible_meetings=accessible_meetings,
    )

    return render(
        request,
        "analysis/review_queue.html",
        {
            "mentions": mention_list,
            "scope": scope,
            "status": status,
            "category": category,
            "pipeline_version": pipeline_version,
            "project_id": project_id,
            "meeting_id": meeting_id,
            "selected_meeting": selected_meeting,
            "max_confidence": max_confidence,
            "scope_review_qs": _review_filter_qs(filters, scope="review"),
            "scope_all_qs": _review_filter_qs(filters, scope="all"),
            "filters_active": bool(
                project_id
                or meeting_id
                or status
                or category
                or pipeline_version
                or max_confidence_value < 1.0
            ),
            "statuses": ui_adjudication_status_choices(),
            "categories": EntityCategory.choices,
            "pipeline_versions": pipeline_versions,
            "projects": projects,
            "meetings": meetings_for_filter,
            "can_bulk_review": any(m.can_review for m in mention_list),
            "hygiene_stats": hygiene_stats,
            "can_prune_ner_history": can_prune,
        },
    )


def _meetings_for_ner_history_prune(user):
    """Staff: all meetings. PM: meetings in managed projects only."""
    if not can_cleanup_orphan_entities(user):
        return Meeting.objects.none()
    if getattr(user, "is_staff", False) or getattr(user, "is_superuser", False):
        return Meeting.objects.all()
    return Meeting.objects.filter(project_id__in=managed_project_ids(user))


@login_required
def prune_superseded_ner_history(request):
    """POST: materialize NerRunHistory, delete soft-superseded mentions, clean orphans."""
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])
    if not can_cleanup_orphan_entities(request.user):
        raise PermissionDenied

    meetings = _meetings_for_ner_history_prune(request.user)
    result = run_prune_superseded_ner_history(meetings=meetings, dry_run=False)
    if (
        result["history_rows"]
        or result["mentions_deleted"]
        or result["orphans_deleted"]
    ):
        messages.success(
            request,
            (
            _(
                "Pruned NER history: {meetings} meetings, "
                "{history} history rows, "
                "{mentions} superseded mentions deleted, "
                "{orphans} orphan entities removed."
            ).format(
                meetings=result["meetings_touched"],
                history=result["history_rows"],
                mentions=result["mentions_deleted"],
                orphans=result["orphans_deleted"],
            ),
            ),
        )
    else:
        messages.info(request, _("No soft-superseded NER history to prune."))
    return redirect(reverse("analysis:review_queue"))


_ENTITY_SORT_FIELDS = {
    "canonical_name": "canonical_name",
    "category": "category",
    "project": "project__name",
    "aliases": "aliases",
    "mentions": "mention_count",
}
_ENTITY_FILTER_NONE_ALIAS = "__none__"
_ENTITY_FILTER_GLOBAL_PROJECT = "global"


def _orphan_entities_for_user(user):
    """
    Dictionary rows with no active (non-rejected) mentions.

    Staff/superuser: any project or global. Project managers: only entities in
    projects they manage (not global rows).
    """
    qs = EntityDictionary.objects.annotate(
        active_mention_count=Count(
            "mentions",
            filter=~Q(
                mentions__adjudication_status=EntityMention.AdjudicationStatus.REJECTED
            ),
        )
    ).filter(active_mention_count=0)
    if not can_cleanup_orphan_entities(user):
        return qs.none()
    if getattr(user, "is_staff", False) or getattr(user, "is_superuser", False):
        return qs
    return qs.filter(project_id__in=managed_project_ids(user))


def _entity_text_matches_query(canonical_name, description, aliases, query_cf: str) -> bool:
    """Unicode-aware case-insensitive match (SQLite LIKE is ASCII-only)."""
    parts = [canonical_name or "", description or ""]
    if isinstance(aliases, list):
        parts.extend(str(alias) for alias in aliases)
    elif aliases:
        parts.append(str(aliases))
    return any(query_cf in part.casefold() for part in parts)


def _filter_entities_by_query(entities, query: str):
    query_cf = query.casefold()
    matched_ids = [
        entity_id
        for entity_id, name, description, aliases in entities.values_list(
            "id", "canonical_name", "description", "aliases"
        )
        if _entity_text_matches_query(name, description, aliases, query_cf)
    ]
    return entities.filter(id__in=matched_ids)


def _entity_dictionary_qs(
    categories=None,
    query="",
    sort="category",
    projects=None,
    aliases=None,
    mentions=None,
):
    params = []
    for value in categories or ():
        params.append(("category", value))
    if query:
        params.append(("q", query))
    if sort and sort != "category":
        params.append(("sort", sort))
    for value in projects or ():
        params.append(("project", value))
    for value in aliases or ():
        params.append(("alias", value))
    for value in mentions or ():
        params.append(("mentions", str(value)))
    return urlencode(params)


def _entity_sort_toggle(field, current_sort):
    if current_sort == field:
        return f"-{field}"
    if current_sort == f"-{field}":
        return field
    return field


def _entity_column_filter_options(
    entities, selected_projects, selected_aliases, selected_mentions, selected_categories
):
    project_options = []
    seen_projects = set()
    for project_id, project_name in entities.values_list(
        "project_id", "project__name"
    ).distinct():
        if project_id is None:
            value = _ENTITY_FILTER_GLOBAL_PROJECT
            label = _("Global")
        else:
            value = str(project_id)
            label = project_name or _("Untitled")
        if value in seen_projects:
            continue
        seen_projects.add(value)
        project_options.append(
            {
                "value": value,
                "label": label,
                "selected": value in selected_projects,
            }
        )
    project_options.sort(
        key=lambda item: (
            item["value"] != _ENTITY_FILTER_GLOBAL_PROJECT,
            item["label"].lower(),
        )
    )

    alias_labels = set()
    has_empty_aliases = False
    for aliases in entities.values_list("aliases", flat=True):
        if not aliases:
            has_empty_aliases = True
            continue
        for alias in aliases:
            text = str(alias).strip()
            if text:
                alias_labels.add(text)
    alias_options = []
    if has_empty_aliases:
        alias_options.append(
            {
                "value": _ENTITY_FILTER_NONE_ALIAS,
                "label": _("No aliases"),
                "selected": _ENTITY_FILTER_NONE_ALIAS in selected_aliases,
            }
        )
    alias_options.extend(
        {
            "value": alias,
            "label": alias,
            "selected": alias in selected_aliases,
        }
        for alias in sorted(alias_labels, key=str.lower)
    )

    mention_options = [
        {
            "value": str(count),
            "label": f"{count}×",
            "selected": str(count) in selected_mentions,
        }
        for count in sorted(entities.values_list("mention_count", flat=True).distinct())
    ]

    category_options = [
        {
            "value": value,
            "label": label,
            "selected": value in selected_categories,
        }
        for value, label in EntityCategory.choices
    ]
    present_categories = set(entities.values_list("category", flat=True).distinct())
    category_options = [
        opt for opt in category_options if opt["value"] in present_categories
    ]

    return project_options, alias_options, mention_options, category_options


@login_required
def entity_dictionary(request):
    # accessible_project_filter returns empty Q() for staff/superuser ("all").
    # Do not OR that with project__isnull: Django collapses `Q(x) | Q()` to `Q(x)`,
    # which hides every project-scoped entity.
    from apps.meetings.views import _get_cat_info

    entities = EntityDictionary.objects.select_related("project")
    access_q = accessible_project_filter(request.user)
    if access_q:
        entities = entities.filter(Q(project__isnull=True) | access_q)

    selected_categories = [v for v in request.GET.getlist("category") if v]
    query = request.GET.get("q", "").strip()
    sort = request.GET.get("sort", "category")
    selected_projects = [value for value in request.GET.getlist("project") if value]
    selected_aliases = [value for value in request.GET.getlist("alias") if value]
    selected_mentions = [value for value in request.GET.getlist("mentions") if value]
    allowed_sorts = set(_ENTITY_SORT_FIELDS) | {f"-{key}" for key in _ENTITY_SORT_FIELDS}
    if sort not in allowed_sorts:
        sort = "category"

    # Validate categories against taxonomy
    selected_categories = [
        v for v in selected_categories if v in EntityCategory.values
    ]

    if query:
        entities = _filter_entities_by_query(entities, query)

    accessible_meeting_ids = get_accessible_meetings(request.user).values("pk")
    entities = entities.annotate(
        mention_count=Count(
            "mentions",
            filter=Q(mentions__meeting_id__in=accessible_meeting_ids)
            & ~Q(
                mentions__adjudication_status=EntityMention.AdjudicationStatus.REJECTED
            ),
        )
    )
    (
        project_options,
        alias_options,
        mention_options,
        category_options,
    ) = _entity_column_filter_options(
        entities,
        selected_projects,
        selected_aliases,
        selected_mentions,
        selected_categories,
    )

    if selected_projects:
        project_q = Q()
        project_ids = []
        for value in selected_projects:
            if value == _ENTITY_FILTER_GLOBAL_PROJECT:
                project_q |= Q(project__isnull=True)
            else:
                project_ids.append(value)
        if project_ids:
            project_q |= Q(project_id__in=project_ids)
        entities = entities.filter(project_q)

    if selected_aliases:
        wanted = set(selected_aliases)
        include_empty = _ENTITY_FILTER_NONE_ALIAS in wanted
        wanted_aliases = wanted - {_ENTITY_FILTER_NONE_ALIAS}
        matching_ids = []
        for entity_id, aliases in entities.values_list("id", "aliases"):
            alias_list = aliases or []
            if include_empty and not alias_list:
                matching_ids.append(entity_id)
                continue
            if wanted_aliases and any(alias in wanted_aliases for alias in alias_list):
                matching_ids.append(entity_id)
        entities = entities.filter(id__in=matching_ids)

    if selected_mentions:
        try:
            mention_counts = [int(value) for value in selected_mentions]
        except ValueError:
            selected_mentions = []
            mention_counts = []
        if mention_counts:
            entities = entities.filter(mention_count__in=mention_counts)

    if selected_categories:
        entities = entities.filter(category__in=selected_categories)

    category_counts = {
        row["category"]: row["total"]
        for row in entities.order_by()
        .values("category")
        .annotate(total=Count("pk", distinct=True))
    }
    all_count = sum(category_counts.values())

    sort_key = sort.lstrip("-")
    order_field = _ENTITY_SORT_FIELDS[sort_key]
    if sort.startswith("-"):
        order_field = f"-{order_field}"
    secondary = "canonical_name" if sort_key != "canonical_name" else "category"
    entities = entities.order_by(order_field, secondary)

    for e in entities:
        e.cat_info = _get_cat_info(e.category)

    can_cleanup = can_cleanup_orphan_entities(request.user)
    orphan_count = _orphan_entities_for_user(request.user).count() if can_cleanup else 0

    all_chip_href = _entity_dictionary_qs(
        query=query,
        sort=sort,
        projects=selected_projects,
        aliases=selected_aliases,
        mentions=selected_mentions,
    )
    clear_search_href = _entity_dictionary_qs(
        categories=selected_categories,
        sort=sort,
        projects=selected_projects,
        aliases=selected_aliases,
        mentions=selected_mentions,
    )
    category_chips = [
        {
            "value": value,
            "label": _get_cat_info(value)["label"],
            "display": display,
            "count": category_counts.get(value, 0),
            "active": value in selected_categories,
            "href": (
                # If this specific category is the ONLY one selected, clicking it clears it (goes to "All")
                all_chip_href
                if selected_categories == [value]
                else _entity_dictionary_qs(
                    categories=[value],
                    query=query,
                    sort=sort,
                    projects=selected_projects,
                    aliases=selected_aliases,
                    mentions=selected_mentions,
                )
            ),
        }
        for value, display in EntityCategory.choices
    ]
    column_filters = {
        "category": {
            "param": "category",
            "options": category_options,
            "active": bool(selected_categories),
            "clear_href": _entity_dictionary_qs(
                query=query,
                sort=sort,
                projects=selected_projects,
                aliases=selected_aliases,
                mentions=selected_mentions,
            ),
        },
        "project": {
            "param": "project",
            "options": project_options,
            "active": bool(selected_projects),
            "clear_href": _entity_dictionary_qs(
                categories=selected_categories,
                query=query,
                sort=sort,
                aliases=selected_aliases,
                mentions=selected_mentions,
            ),
        },
        "aliases": {
            "param": "alias",
            "options": alias_options,
            "active": bool(selected_aliases),
            "clear_href": _entity_dictionary_qs(
                categories=selected_categories,
                query=query,
                sort=sort,
                projects=selected_projects,
                mentions=selected_mentions,
            ),
        },
        "mentions": {
            "param": "mentions",
            "options": mention_options,
            "active": bool(selected_mentions),
            "clear_href": _entity_dictionary_qs(
                categories=selected_categories,
                query=query,
                sort=sort,
                projects=selected_projects,
                aliases=selected_aliases,
            ),
        },
    }
    sort_headers = []
    for field, label in (
        ("canonical_name", _("Canonical Name")),
        ("category", _("Category")),
        ("project", _("Project")),
        ("aliases", _("Aliases")),
        ("mentions", _("Mentions")),
    ):
        help_text = {
            "aliases": _("Alternative names, spellings, or synonyms that map to the same canonical entity."),
            "mentions": _("How many extracted mentions across meetings are linked to this canonical entity."),
        }.get(field, "")
        column_filter = column_filters.get(field)
        sort_headers.append(
            {
                "field": field,
                "label": label,
                "help_text": help_text,
                "href": _entity_dictionary_qs(
                    categories=selected_categories,
                    query=query,
                    sort=_entity_sort_toggle(field, sort),
                    projects=selected_projects,
                    aliases=selected_aliases,
                    mentions=selected_mentions,
                ),
                "active": sort_key == field,
                "direction": "desc"
                if sort == f"-{field}"
                else "asc"
                if sort == field
                else "",
                "filterable": column_filter is not None,
                "filter": column_filter,
            }
        )

    return render(
        request,
        "analysis/entity_dictionary.html",
        {
            "entities": entities,
            "selected_categories": selected_categories,
            "query": query,
            "sort": sort,
            "selected_projects": selected_projects,
            "selected_aliases": selected_aliases,
            "selected_mentions": selected_mentions,
            "all_chip_href": all_chip_href,
            "clear_search_href": clear_search_href,
            "all_count": all_count,
            "category_chips": category_chips,
            "sort_headers": sort_headers,
            "can_cleanup_orphans": can_cleanup,
            "orphan_count": orphan_count,
        },
    )


@login_required
def cleanup_orphan_entities(request):
    """Hard-delete dictionary rows with zero active (non-rejected) mentions."""
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])
    if not can_cleanup_orphan_entities(request.user):
        raise PermissionDenied

    orphans = _orphan_entities_for_user(request.user)
    deleted_count = orphans.count()
    if deleted_count:
        orphans.delete()
        messages.success(
            request,
            ngettext(
                "Deleted {count} orphaned entity with no active mentions.",
                "Deleted {count} orphaned entities with no active mentions.",
                deleted_count,
            ).format(count=deleted_count),
        )
    else:
        messages.info(request, _("No orphaned entities to delete."))
    return redirect(reverse("analysis:entity_dictionary"))


def _entity_first_occurrence_href(mention):
    href = reverse("meetings:detail", args=[mention.meeting_id])
    href = f"{href}?{urlencode({'mention': str(mention.id)})}"
    if mention.speaker_turn_id:
        href = f"{href}#turn-{mention.speaker_turn_id}"
    return href


def _meeting_date_label(meeting):
    from django.utils.formats import date_format

    value = meeting.meeting_date or meeting.created_at
    return date_format(value, "M j, Y")


@login_required
def meeting_ner_runs(request, meeting_id):
    """Popup partial: active + compact NerRunHistory for a meeting."""
    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("analysis_state"),
        id=meeting_id,
    )
    runs = list_ner_run_history(meeting)
    return render(
        request,
        "analysis/partials/ner_runs_panel.html",
        {
            "meeting": meeting,
            "runs": runs,
            "empty_message": _("No NER run history for this meeting."),
        },
    )


@login_required
def entity_meetings(request, entity_id):
    """Popup partial: project meetings that mention an entity, with deep links."""
    from apps.meetings.views import _mention_chrono_key

    entities = EntityDictionary.objects.select_related("project")
    access_q = accessible_project_filter(request.user)
    if access_q:
        entities = entities.filter(Q(project__isnull=True) | access_q)
    entity = get_object_or_404(entities, id=entity_id)

    accessible = get_accessible_meetings(request.user)
    mention_meeting_ids = exclude_rejected_mentions(
        EntityMention.objects.filter(entity=entity)
    ).values("meeting_id")
    meetings_qs = accessible.filter(id__in=mention_meeting_ids)
    if entity.project_id:
        meetings_qs = meetings_qs.filter(project_id=entity.project_id)

    mentions = exclude_rejected_mentions(
        EntityMention.objects.filter(entity=entity, meeting__in=meetings_qs)
        .select_related("meeting", "speaker_turn")
        .order_by("meeting_id", "start_s", "created_at")
    )
    mentions_by_meeting = {}
    for mention in mentions:
        mentions_by_meeting.setdefault(mention.meeting_id, []).append(mention)

    meeting_rows = []
    for meeting in meetings_qs.order_by("-meeting_date", "-created_at", "title"):
        meeting_mentions = mentions_by_meeting.get(meeting.id)
        if not meeting_mentions:
            continue

        ordered_mentions = sorted(meeting_mentions, key=_mention_chrono_key)
        first = ordered_mentions[0]
        meeting_rows.append(
            {
                "title": meeting.title,
                "date_label": _meeting_date_label(meeting),
                "mention_count": len(meeting_mentions),
                "mention_id": str(first.id),
                "href": _entity_first_occurrence_href(first),
            }
        )

    # Highest mention counts first; date order from the queryset is the tie-breaker.
    meeting_rows.sort(key=lambda row: row["mention_count"], reverse=True)

    project_label = entity.project.name if entity.project_id else _("Global")
    return render(
        request,
        "analysis/partials/entity_meetings_panel.html",
        {
            "entity_name": entity.canonical_name,
            "category_label": f"{entity.get_category_display()} · {project_label}",
            "meetings": meeting_rows,
            "empty_message": _("No meetings found for this entity in the project."),
        },
    )


@login_required
def mention_action(request, mention_id, action):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    mention = get_object_or_404(
        EntityMention.objects.select_related("meeting", "meeting__project", "entity"),
        id=mention_id,
    )
    if not can_review_meeting(request.user, mention.meeting):
        raise PermissionDenied
    if action not in {"approve", "reject", "change"}:
        return HttpResponseBadRequest(_("Unsupported mention action"))

    field_changes = {}
    if action == "approve":
        event_type = EntityMentionEvent.EventType.APPROVED
        field_changes = _set_field(
            mention,
            "adjudication_status",
            EntityMention.AdjudicationStatus.APPROVED,
            field_changes,
        )
        field_changes = _set_field(mention, "needs_human_review", False, field_changes)
    elif action == "reject":
        event_type = EntityMentionEvent.EventType.REJECTED
        field_changes = _set_field(
            mention,
            "adjudication_status",
            EntityMention.AdjudicationStatus.REJECTED,
            field_changes,
        )
        field_changes = _set_field(mention, "needs_human_review", False, field_changes)
    else:
        event_type = EntityMentionEvent.EventType.CHANGED
        try:
            field_changes = _apply_change_fields(mention, request.POST, field_changes)
        except InvalidMentionChange as exc:
            return HttpResponseBadRequest(str(exc))
        if "adjudication_status" not in request.POST:
            field_changes = _set_field(
                mention,
                "adjudication_status",
                EntityMention.AdjudicationStatus.CHANGED,
                field_changes,
            )
        field_changes = _set_field(mention, "needs_human_review", False, field_changes)

    mention.save(update_fields=[*field_changes.keys(), "updated_at"])
    _create_event(mention, event_type, request, field_changes)
    recompute_meeting_ner_status(mention.meeting)
    mark_analytics_stale_if_needed(mention.meeting)

    if getattr(request, "htmx", False):
        scope = request.POST.get("scope", "")
        if scope == "review" and not mention.needs_human_review:
            return HttpResponse("")
        mention = EntityMention.objects.select_related(
            "meeting", "speaker_turn", "entity"
        ).get(id=mention.id)
        from apps.meetings.views import _get_cat_info
        mention.cat_info = _get_cat_info(mention.category)
        mention.can_review = can_review_meeting(request.user, mention.meeting)
        return render(
            request,
            "analysis/partials/mention_row.html",
            {
                "mention": mention,
                "categories": EntityCategory.choices,
                "scope": scope if scope in {"review", "all"} else "",
            },
        )

    # Check if we came from the inline editor
    next_url = request.POST.get("next")
    if next_url:
        return redirect(next_url)

    return redirect(_review_url())


@login_required
def create_and_link_entity(request, mention_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    mention = get_object_or_404(
        EntityMention.objects.select_related("meeting", "meeting__project"),
        id=mention_id,
    )
    if not can_review_meeting(request.user, mention.meeting):
        raise PermissionDenied

    canonical_name = (request.POST.get("canonical_name") or "").strip()
    category = (request.POST.get("category") or "").strip()
    if not canonical_name:
        return HttpResponseBadRequest("canonical_name is required")
    if category not in EntityCategory.values:
        return HttpResponseBadRequest(_("Invalid category"))

    aliases = list(
        dict.fromkeys(
            value
            for value in (mention.mention_text, canonical_name)
            if value
        )
    )
    entity, _created = get_or_create_manual_entity(
        mention.meeting,
        canonical_name,
        category,
        aliases=aliases,
    )

    field_changes = {}
    if mention.entity_id != entity.id:
        field_changes["entity"] = {
            "old": str(mention.entity_id) if mention.entity_id else None,
            "new": str(entity.id),
        }
        mention.entity = entity
    field_changes = _set_field(mention, "category", category, field_changes)
    field_changes = _set_field(
        mention, "normalized_text", canonical_name, field_changes
    )

    if field_changes:
        mention.save(update_fields=[*field_changes.keys(), "updated_at"])
        _create_event(
            mention,
            EntityMentionEvent.EventType.CHANGED,
            request,
            field_changes,
        )
        recompute_meeting_ner_status(mention.meeting)
        mark_analytics_stale_if_needed(mention.meeting)

    editor_url = reverse("analysis:inline_editor", args=[mention.meeting_id])
    return redirect(f"{editor_url}?mention={mention.id}")


@login_required
def bulk_review(request):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    action = request.POST.get("action")
    mention_ids = request.POST.getlist("mention_ids")
    if action not in {"approve", "reject"}:
        return HttpResponseBadRequest(_("Unsupported bulk action"))
    if not mention_ids:
        messages.warning(request, _("Select at least one mention for bulk review."))
        return redirect(_review_url(request.POST))

    target_status = (
        EntityMention.AdjudicationStatus.APPROVED
        if action == "approve"
        else EntityMention.AdjudicationStatus.REJECTED
    )
    mentions = EntityMention.objects.filter(
        id__in=mention_ids,
        meeting__in=get_accessible_meetings(request.user),
    ).select_related("meeting")
    reviewed_count = 0
    for mention in mentions:
        if not can_review_meeting(request.user, mention.meeting):
            raise PermissionDenied
        field_changes = {}
        field_changes = _set_field(
            mention, "adjudication_status", target_status, field_changes
        )
        field_changes = _set_field(mention, "needs_human_review", False, field_changes)
        mention.save(update_fields=[*field_changes.keys(), "updated_at"])
        _create_event(
            mention,
            EntityMentionEvent.EventType.BULK_REVIEWED,
            request,
            field_changes,
            metadata={"bulk_action": action},
        )
        reviewed_count += 1
        recompute_meeting_ner_status(mention.meeting)
        mark_analytics_stale_if_needed(mention.meeting)

    messages.success(
        request,
        ngettext(
            "Reviewed {count} mention.",
            "Reviewed {count} mentions.",
            reviewed_count,
        ).format(count=reviewed_count),
    )
    return redirect(_review_url(request.POST))


@login_required
def inline_editor(request, meeting_id):
    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    if not can_review_meeting(request.user, meeting):
        raise PermissionDenied

    selected_mention_id = request.GET.get("mention") or ""
    mention_order = ("speaker_turn__start_s", "start_s", "mention_text")

    # Prefer the needs-review queue; reviewers may also open any meeting mention.
    # Keep the sidebar queue intact when jumping to a specific mention.
    # Rejected mentions stay out of the editor sidebar navigation.
    pending_mentions = exclude_rejected_mentions(
        EntityMention.objects.filter(meeting=meeting, needs_human_review=True)
    ).order_by(*mention_order)
    sidebar_shows_all = False

    active_mention = None
    if selected_mention_id:
        active_mention = exclude_rejected_mentions(
            EntityMention.objects.filter(meeting=meeting, id=selected_mention_id)
        ).order_by(*mention_order).first()

    if not pending_mentions.exists():
        pending_mentions = exclude_rejected_mentions(
            EntityMention.objects.filter(meeting=meeting)
        ).order_by(*mention_order)
        sidebar_shows_all = True
        if not pending_mentions.exists():
            messages.info(request, _("No mentions to edit in this meeting."))
            return redirect(reverse("meetings:detail", args=[meeting_id]))

    if active_mention is None:
        active_mention = pending_mentions.first()
    active_mention.confidence_percent = int((active_mention.confidence or 0) * 100)
    
    # Get all turns for context
    mentions_qs = EntityMention.objects.select_related("entity").prefetch_related("events").order_by("start_s")
    turns = (
        SpeakerTurn.objects.filter(meeting=meeting)
        .select_related("meeting_speaker", "meeting_speaker__speaker")
        .prefetch_related(Prefetch("entitymention_set", queryset=mentions_qs))
        .order_by("start_s", "source_turn_id")
    )
    
    # Process turns for inline mentions, highlighting the active one
    from apps.meetings.views import _render_inline_mentions
    for turn in turns:
        if turn.id == active_mention.speaker_turn_id:
            turn.is_active = True
        turn.rendered_text = _render_inline_mentions(
            turn.text,
            turn.entitymention_set.all(),
            active_mention_id=active_mention.id,
        )

    # Stats for the sidebar — progress tracks adjudication, not needs_human_review.
    # Rejected mentions are excluded from the denominator (same as the sidebar list).
    settled_statuses = (
        EntityMention.AdjudicationStatus.APPROVED,
        EntityMention.AdjudicationStatus.CHANGED,
        EntityMention.AdjudicationStatus.MERGED,
    )
    active_mentions = exclude_rejected_mentions(
        EntityMention.objects.filter(meeting=meeting)
    )
    total_mentions = active_mentions.count()
    total_reviewed = active_mentions.filter(
        adjudication_status__in=settled_statuses
    ).count()
    total_to_review = total_mentions - total_reviewed
    progress_percent = (
        int((total_reviewed / total_mentions) * 100) if total_mentions > 0 else 0
    )
    progress_dashoffset = (
        int(138.2 * (1 - (total_reviewed / total_mentions)))
        if total_mentions > 0
        else 138.2
    )

    reviewed_mentions = active_mentions.filter(
        adjudication_status__in=settled_statuses
    ).order_by("-updated_at")[:10]

    # Outcome counts for already-adjudicated mentions (includes rejected, which
    # are excluded from the progress ring denominator above).
    outcome_status_order = (
        EntityMention.AdjudicationStatus.APPROVED,
        EntityMention.AdjudicationStatus.CHANGED,
        EntityMention.AdjudicationStatus.REJECTED,
        EntityMention.AdjudicationStatus.MERGED,
    )
    status_labels = dict(EntityMention.AdjudicationStatus.choices)
    outcome_counts = {
        row["adjudication_status"]: row["total"]
        for row in (
            EntityMention.objects.filter(meeting=meeting)
            .exclude(adjudication_status=EntityMention.AdjudicationStatus.DRAFT)
            .values("adjudication_status")
            .annotate(total=Count("id"))
        )
    }
    draft_label = status_labels[EntityMention.AdjudicationStatus.DRAFT]
    review_status_breakdown = [
        {
            "status": status,
            "label": status_labels[status],
            "from_label": draft_label,
            "count": outcome_counts.get(status, 0),
            "chip_class": {
                EntityMention.AdjudicationStatus.APPROVED: "ner-done",
                EntityMention.AdjudicationStatus.CHANGED: "ner-rev",
                EntityMention.AdjudicationStatus.REJECTED: "ner-err",
                EntityMention.AdjudicationStatus.MERGED: "ner-pend",
            }.get(status, "ner-pend"),
        }
        for status in outcome_status_order
        if outcome_counts.get(status, 0) > 0
    ]

    # Save & Next jumps to the next unsettled mention (wraps to first if needed).
    unsettled_ids = set(
        active_mentions.exclude(adjudication_status__in=settled_statuses)
        .exclude(id=active_mention.id)
        .values_list("id", flat=True)
    )
    editor_url = reverse("analysis:inline_editor", args=[meeting.id])
    if unsettled_ids:
        ordered_ids = list(
            active_mentions.order_by(*mention_order).values_list("id", flat=True)
        )
        try:
            active_idx = ordered_ids.index(active_mention.id)
        except ValueError:
            active_idx = -1
        next_id = next(
            (mention_id for mention_id in ordered_ids[active_idx + 1 :] if mention_id in unsettled_ids),
            None,
        )
        if next_id is None:
            next_id = next(
                (mention_id for mention_id in ordered_ids if mention_id in unsettled_ids),
                None,
            )
        editor_next_url = f"{editor_url}?mention={next_id}" if next_id else editor_url
    else:
        editor_next_url = editor_url

    # Add confidence percent to pending mentions for the sidebar
    for m in pending_mentions:
        m.confidence_percent = int((m.confidence or 0) * 100)

    # Categories with color info for the UI
    from apps.meetings.views import _get_cat_info
    categories_with_info = []
    for value, label in EntityCategory.choices:
        info = _get_cat_info(value)
        categories_with_info.append({
            "value": value,
            "label": label,
            "color": info["color"]
        })

    return render(
        request,
        "analysis/mention_editor.html",
        {
            "meeting": meeting,
            "active_mention": active_mention,
            "turns": turns,
            "pending_mentions": pending_mentions,
            "reviewed_mentions": reviewed_mentions,
            "sidebar_shows_all": sidebar_shows_all,
            "total_to_review": total_to_review,
            "total_reviewed": total_reviewed,
            "total_mentions": total_mentions,
            "progress_percent": progress_percent,
            "progress_dashoffset": progress_dashoffset,
            "review_status_breakdown": review_status_breakdown,
            "editor_next_url": editor_next_url,
            "categories": categories_with_info,
            "entities": _project_or_global_entities(meeting).order_by(
                "category", "canonical_name"
            ),
            "statuses": ui_adjudication_status_choices(),
            "can_edit": can_edit_meeting(request.user, meeting),
        },
    )


@login_required
def mark_all_reviewed(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])
    
    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    if not can_review_meeting(request.user, meeting):
        raise PermissionDenied
    mentions = EntityMention.objects.filter(meeting=meeting, needs_human_review=True)
    count = mentions.count()
    
    for mention in mentions:
        field_changes = {}
        field_changes = _set_field(
            mention, "adjudication_status", EntityMention.AdjudicationStatus.APPROVED, field_changes
        )
        field_changes = _set_field(mention, "needs_human_review", False, field_changes)
        mention.save(update_fields=[*field_changes.keys(), "updated_at"])
        _create_event(
            mention,
            EntityMentionEvent.EventType.BULK_REVIEWED,
            request,
            field_changes,
            metadata={"scope": "meeting_mark_all_reviewed"},
        )
        
    messages.success(
        request,
        ngettext(
            "Marked {count} mention as reviewed.",
            "Marked {count} mentions as reviewed.",
            count,
        ).format(count=count),
    )
    recompute_meeting_ner_status(meeting)
    mark_analytics_stale_if_needed(meeting)
    return redirect(reverse("meetings:detail", args=[meeting_id]))


@login_required
def bulk_recategorize_entity(request, meeting_id):
    """Move all active Found Entities row occurrences into a new category."""
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    if not can_review_meeting(request.user, meeting):
        raise PermissionDenied

    entity_key = (request.POST.get("entity_key") or "").strip()
    new_category = (request.POST.get("category") or "").strip()
    expected_raw = (request.POST.get("expected_count") or "").strip()
    detail_url = reverse("meetings:detail", args=[meeting_id])

    if not entity_key or ":" not in entity_key:
        return HttpResponseBadRequest(_("Unknown entity group"))
    if new_category not in EntityCategory.values:
        return HttpResponseBadRequest(_("Invalid category"))

    expected_count = None
    if expected_raw:
        try:
            expected_count = int(expected_raw)
        except (TypeError, ValueError):
            return HttpResponseBadRequest(_("Invalid expected count"))
        if expected_count < 0:
            return HttpResponseBadRequest(_("Invalid expected count"))

    from apps.meetings.views import _iter_unique_mentions, _mention_entity_key

    stale_message = _(
        "This entity group changed since the page was loaded. Refresh and try again."
    )
    changed_count = 0

    with transaction.atomic():
        active_qs = exclude_rejected_mentions(
            EntityMention.objects.filter(meeting=meeting).select_related(
                "entity", "meeting", "meeting__project"
            )
        )
        matching_ids = [
            mention.id
            for mention in active_qs
            if _mention_entity_key(mention) == entity_key
        ]
        if not matching_ids:
            messages.error(request, stale_message)
            return redirect(detail_url)

        locked_ids = list(
            EntityMention.objects.select_for_update()
            .filter(id__in=matching_ids, meeting=meeting)
            .order_by("id")
            .values_list("id", flat=True)
        )
        locked = list(
            EntityMention.objects.filter(id__in=locked_ids)
            .select_related("entity", "meeting", "meeting__project")
            .order_by("id")
        )
        mentions = [
            mention
            for mention in locked
            if (
                mention.adjudication_status
                != EntityMention.AdjudicationStatus.REJECTED
                and _mention_entity_key(mention) == entity_key
            )
        ]
        unique_count = len(list(_iter_unique_mentions(mentions)))
        if not mentions or (
            expected_count is not None and unique_count != expected_count
        ):
            messages.error(request, stale_message)
            return redirect(detail_url)

        source_category = mentions[0].category
        if source_category == new_category:
            messages.info(
                request,
                _("All occurrences are already in this category."),
            )
            return redirect(detail_url)

        event_metadata = {
            "bulk_action": "recategorize",
            "entity_key": entity_key,
            "from_category": source_category,
            "new_category": new_category,
        }
        for mention in mentions:
            if mention.category == new_category:
                continue
            field_changes = {}
            try:
                field_changes, _entity = _relink_to_category(
                    mention,
                    {},
                    field_changes,
                    new_category,
                    mention.entity,
                )
            except InvalidMentionChange as exc:
                transaction.set_rollback(True)
                return HttpResponseBadRequest(str(exc))
            field_changes = _set_field(
                mention,
                "adjudication_status",
                EntityMention.AdjudicationStatus.CHANGED,
                field_changes,
            )
            field_changes = _set_field(
                mention, "needs_human_review", False, field_changes
            )
            if not field_changes:
                continue
            mention.save(update_fields=[*field_changes.keys(), "updated_at"])
            _create_event(
                mention,
                EntityMentionEvent.EventType.CHANGED,
                request,
                field_changes,
                metadata=event_metadata,
            )
            changed_count += 1

        if changed_count:
            recompute_meeting_ner_status(meeting)
            mark_analytics_stale_if_needed(meeting)

    if changed_count:
        messages.success(
            request,
            ngettext(
                "Updated category for {count} occurrence.",
                "Updated category for {count} occurrences.",
                changed_count,
            ).format(count=changed_count),
        )
    else:
        messages.info(
            request,
            _("All occurrences are already in this category."),
        )
    return redirect(detail_url)


def _set_field(mention, field_name, value, field_changes):
    old_value = getattr(mention, field_name)
    if old_value != value:
        field_changes[field_name] = {"old": old_value, "new": value}
        setattr(mention, field_name, value)
    return field_changes


def ui_adjudication_status_choices():
    """Statuses offered in review UI. MERGED stays in the schema for later use."""
    return [
        choice
        for choice in EntityMention.AdjudicationStatus.choices
        if choice[0] != EntityMention.AdjudicationStatus.MERGED
    ]


def get_or_create_manual_entity(meeting, canonical_name, category, aliases=None):
    """Create or reuse a project-scoped EntityDictionary entry from manual review."""
    alias_list = list(
        dict.fromkeys(value for value in (aliases or ()) if value)
    )
    entity, created = EntityDictionary.objects.get_or_create(
        project=meeting.project,
        canonical_name=canonical_name,
        category=category,
        defaults={
            "aliases": alias_list,
            "canonicalization_method": "manual",
            "source": "manual",
            "taxonomy_version": "v0.1",
        },
    )
    if not created and alias_list:
        merged_aliases = list(dict.fromkeys([*(entity.aliases or []), *alias_list]))
        if merged_aliases != entity.aliases:
            entity.aliases = merged_aliases
            entity.save(update_fields=["aliases"])
    return entity, created


class InvalidMentionChange(ValueError):
    """Raised when a mention change payload cannot be applied."""


def _project_or_global_entities(meeting):
    return EntityDictionary.objects.filter(
        Q(project=meeting.project) | Q(project__isnull=True),
    )


def _lookup_scoped_entity(meeting, entity_id):
    try:
        parsed_id = UUID(str(entity_id))
    except (ValueError, TypeError, AttributeError):
        return None
    return _project_or_global_entities(meeting).filter(id=parsed_id).first()


def _canonical_name_for_relink(mention, data, entity):
    posted = (data.get("normalized_text") or "").strip()
    if posted:
        return posted
    if entity is not None and entity.canonical_name:
        return entity.canonical_name
    return (mention.normalized_text or mention.mention_text or "").strip()


def _assign_entity(mention, entity, field_changes):
    new_id = entity.id if entity is not None else None
    if mention.entity_id != new_id:
        field_changes["entity"] = {
            "old": str(mention.entity_id) if mention.entity_id else None,
            "new": str(new_id) if new_id else None,
        }
        mention.entity = entity
    return field_changes


def _relink_to_category(mention, data, field_changes, category, source_entity):
    canonical_name = _canonical_name_for_relink(mention, data, source_entity)
    if not canonical_name:
        raise InvalidMentionChange(_("canonical_name is required"))
    aliases = list(
        dict.fromkeys(
            value for value in (mention.mention_text, canonical_name) if value
        )
    )
    entity, _created = get_or_create_manual_entity(
        mention.meeting,
        canonical_name,
        category,
        aliases=aliases,
    )
    field_changes = _assign_entity(mention, entity, field_changes)
    field_changes = _set_field(mention, "category", entity.category, field_changes)
    return field_changes, entity


def _apply_change_fields(mention, data, field_changes):
    selected_entity = mention.entity
    entity_posted = "entity_id" in data

    if entity_posted:
        raw_id = (data.get("entity_id") or "").strip()
        if raw_id:
            selected_entity = _lookup_scoped_entity(mention.meeting, raw_id)
            if selected_entity is None:
                raise InvalidMentionChange(_("Invalid linked entity"))
        else:
            selected_entity = None

    posted_category = None
    if "category" in data:
        value = data.get("category")
        if value in EntityCategory.values:
            posted_category = value

    if entity_posted:
        if selected_entity is None:
            field_changes = _assign_entity(mention, None, field_changes)
            if posted_category:
                field_changes = _set_field(
                    mention, "category", posted_category, field_changes
                )
        else:
            entity_changed = mention.entity_id != selected_entity.id
            if (
                posted_category
                and posted_category != selected_entity.category
                and not entity_changed
            ):
                field_changes, selected_entity = _relink_to_category(
                    mention,
                    data,
                    field_changes,
                    posted_category,
                    selected_entity,
                )
            else:
                # A newly selected entity wins over a stale Category field.
                field_changes = _assign_entity(
                    mention, selected_entity, field_changes
                )
                field_changes = _set_field(
                    mention, "category", selected_entity.category, field_changes
                )
    elif posted_category:
        if (
            selected_entity is not None
            and selected_entity.category != posted_category
        ):
            field_changes, selected_entity = _relink_to_category(
                mention, data, field_changes, posted_category, selected_entity
            )
        else:
            field_changes = _set_field(
                mention, "category", posted_category, field_changes
            )

    # mention_text is intentionally omitted: it must stay a verbatim transcript
    # substring so highlighting stays aligned with SpeakerTurn / segment text.
    allowed_fields = {
        "normalized_text",
        "adjudication_status",
        "canonical_name_hint",
        "context_evidence",
    }
    for field_name in allowed_fields:
        if field_name not in data:
            continue

        value = data[field_name]
        if field_name == "adjudication_status":
            writable = {v for v, _ in ui_adjudication_status_choices()}
            if value not in writable:
                continue
        else:
            value = value.strip()
            if not value and getattr(mention, field_name):
                continue

        field_changes = _set_field(mention, field_name, value, field_changes)
    return field_changes


def _create_event(mention, event_type, request, field_changes, metadata=None):
    actor_user = request.user if request.user.is_authenticated else None
    EntityMentionEvent.objects.create(
        mention=mention,
        actor_user=actor_user,
        event_type=event_type,
        source="human",
        field_changes=field_changes,
        metadata=metadata or {},
    )


def _review_url(data=None):
    params = _review_filter_params(data)
    if not params:
        params = {"scope": "all"}
    return f"{reverse('analysis:review_queue')}?{urlencode(params)}"
