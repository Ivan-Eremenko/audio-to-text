from django.contrib import messages
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.db.models import Count, Prefetch, Q
from django.db.models.functions import TruncDate
from django.http import HttpResponse, HttpResponseBadRequest, HttpResponseNotAllowed, Http404
from django.core.exceptions import PermissionDenied
from django.shortcuts import get_object_or_404, redirect, render
from django.core.paginator import Paginator
from django.urls import reverse
from django.utils import timezone
from django.utils.html import conditional_escape, format_html
from django.utils.http import url_has_allowed_host_and_scheme
from django.utils.safestring import mark_safe
from django.utils.translation import gettext as _
from django.utils.translation import ngettext
from urllib.parse import urlencode
from datetime import date as date_cls
import json

from apps.analysis.entity_normalize_pipeline import run_meeting_entity_normalize
from apps.analysis.entity_normalize_report import (
    ENTITY_NORMALIZE_REPORT_SESSION_KEY,
    ENTITY_NORMALIZE_REPORT_TAG,
    build_normalize_ui_report,
    ui_report_from_audit,
)
from apps.analysis.entity_summary_jobs import (
    create_queued_entity_summary_job_for_meeting,
    get_active_entity_summary_job_for_meeting,
    get_latest_entity_summary_job_for_meeting,
)
from apps.analysis.entity_summary_export import (
    DEFAULT_ENTITY_SUMMARY_CATEGORIES,
    _speaker_label,
)
from apps.analysis.entity_summary_models import (
    entity_summary_lm_available,
    load_entity_summary_model_catalog,
)
from apps.analysis.entity_summary_report import (
    _truncate as _entity_summary_truncate,
    ui_report_from_audit as entity_summary_ui_report_from_audit,
    with_live_entity_summary_items,
)
from apps.analysis.services import (
    count_ner_run_history,
    count_superseded_ner_runs,
    exclude_rejected_mentions,
)
from src.llm.providers.cursor_cli_provider import (
    CursorCliConfigError,
    CursorCliProvider,
    cursor_cli_available,
)
from apps.analysis.exporters import (
    build_entity_export_queryset,
    entity_export_rows,
    render_entity_export,
)
from apps.analysis.models import (
    EntityMention,
    EntityMentionEvent,
    EntityCategory,
    EntitySummary,
    MeetingAnalysisState,
)
from apps.diarization.audio_samples import (
    ensure_audio_samples,
    ensure_resolved_meeting_audio_path,
    meeting_audio_is_playable,
    slice_meeting_audio_clip,
)
from apps.diarization.models import SpeakerAudioSample, SpeakerTurn, SpeakerTurnSegment
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.meetings.transcript_export import (
    speaker_turn_export_rows,
    render_transcript_export,
)
from apps.analysis.ner_models import load_ner_model_catalog
from apps.analysis.ner_ui import (
    annotate_meeting_ner_actions,
    ner_run_jobs_prefetch,
)
from apps.analysis.meeting_context_ui import (
    annotate_meeting_context_list_chip,
    annotate_meeting_context_ui,
    flash_unseen_meeting_context_job_error,
    meeting_context_jobs_prefetch,
    meeting_summaries_prefetch,
)
from apps.meetings.asr_jobs import create_queued_asr_job_for_meeting
from apps.meetings.asr_ui import (
    ASR_CTRL_MESSAGE_TAG,
    annotate_meeting_asr_actions,
    asr_run_jobs_prefetch,
    suppress_ner_ctas_without_transcript,
)
from apps.meetings.services import (
    MeetingRenameError,
    delete_meeting as destroy_meeting,
    rename_meeting as apply_meeting_rename,
)
from apps.core.i18n import category_chip
from apps.core.job_status import maybe_hx_refresh
from apps.projects.permissions import can_edit_meeting, get_accessible_meetings
from apps.projects.models import ProjectMembership


def _safe_redirect_target(request, fallback: str) -> str:
    candidate = (request.POST.get("next") or "").strip()
    if not candidate:
        return fallback
    # Same-origin relative paths (e.g. /meetings/) are safe redirect targets.
    if candidate.startswith("/") and not candidate.startswith("//"):
        return candidate
    if url_has_allowed_host_and_scheme(
        candidate,
        allowed_hosts={request.get_host()},
        require_https=request.is_secure(),
    ):
        return candidate
    return fallback


def _meeting_list_qs(
    query="",
    status="",
    sort="-created_at",
    projects=None,
    page=None,
    date_from="",
    date_to="",
):
    params = []
    if query:
        params.append(("q", query))
    if status:
        params.append(("status", status))
    if sort and sort != "-created_at":
        params.append(("sort", sort))
    for value in projects or ():
        params.append(("project", value))
    if date_from:
        params.append(("date_from", date_from))
    if date_to:
        params.append(("date_to", date_to))
    if page:
        params.append(("page", str(page)))
    return urlencode(params)


def _parse_meeting_list_date(raw):
    if not raw:
        return None
    try:
        return date_cls.fromisoformat(raw)
    except ValueError:
        return None


def _parse_meeting_list_date_range(request):
    """Return (date_from, date_to), supporting legacy ?date=YYYY-MM-DD."""
    date_from = _parse_meeting_list_date(request.GET.get("date_from", ""))
    date_to = _parse_meeting_list_date(request.GET.get("date_to", ""))
    legacy = _parse_meeting_list_date(request.GET.get("date", ""))
    if legacy and not date_from and not date_to:
        date_from = date_to = legacy
    if date_from and not date_to:
        date_to = date_from
    elif date_to and not date_from:
        date_from = date_to
    if date_from and date_to and date_from > date_to:
        date_from, date_to = date_to, date_from
    return date_from, date_to


def _meeting_day_counts(meetings_qs):
    """Map YYYY-MM-DD -> meeting count for the filtered queryset (pre-date filter)."""
    meeting_ids = meetings_qs.values("pk")
    rows = (
        Meeting.objects.filter(pk__in=meeting_ids)
        .annotate(day=TruncDate("created_at", tzinfo=timezone.get_current_timezone()))
        .values("day")
        .annotate(count=Count("id"))
    )
    return {
        row["day"].isoformat(): row["count"]
        for row in rows
        if row["day"] is not None
    }


def _meeting_sort_toggle(field, current_sort, *, default_desc=False):
    if current_sort == field:
        return f"-{field}"
    if current_sort == f"-{field}":
        return field
    return f"-{field}" if default_desc else field


def _meeting_project_filter_options(meetings_qs, selected_projects):
    options = []
    seen = set()
    for project_id, project_name in (
        meetings_qs.values_list("project_id", "project__name").distinct()
    ):
        if project_id is None:
            continue
        value = str(project_id)
        if value in seen:
            continue
        seen.add(value)
        options.append(
            {
                "value": value,
                "label": project_name or _("Untitled"),
                "selected": value in selected_projects,
            }
        )
    options.sort(key=lambda item: item["label"].lower())
    return options


def _attach_meeting_list_counts(meetings):
    """
    Attach list-row aggregates without multi-relation JOIN Counts.

    Annotating speakers + turns + mentions together forces a cartesian product
    and can take tens of seconds even for a handful of meetings.
    """
    meeting_ids = [meeting.id for meeting in meetings]
    if not meeting_ids:
        return

    speaker_rows = {
        row["meeting_id"]: row
        for row in (
            MeetingSpeaker.objects.filter(meeting_id__in=meeting_ids)
            .values("meeting_id")
            .annotate(
                speaker_total=Count("id"),
                speaker_identified_count=Count(
                    "id",
                    filter=Q(is_identified=True),
                ),
            )
        )
    }
    turn_rows = dict(
        SpeakerTurn.objects.filter(meeting_id__in=meeting_ids)
        .values("meeting_id")
        .annotate(turn_count=Count("id"))
        .values_list("meeting_id", "turn_count")
    )
    mention_rows = {
        row["meeting_id"]: row
        for row in (
            exclude_rejected_mentions(
                EntityMention.objects.filter(meeting_id__in=meeting_ids)
            )
            .values("meeting_id")
            .annotate(
                mention_count=Count("id"),
                review_count=Count("id", filter=Q(needs_human_review=True)),
            )
        )
    }

    for meeting in meetings:
        speakers = speaker_rows.get(meeting.id, {})
        mentions = mention_rows.get(meeting.id, {})
        meeting.speaker_total = speakers.get("speaker_total", 0)
        meeting.speaker_identified_count = speakers.get(
            "speaker_identified_count",
            0,
        )
        meeting.turn_count = turn_rows.get(meeting.id, 0)
        meeting.mention_count = mentions.get("mention_count", 0)
        meeting.review_count = mentions.get("review_count", 0)


@login_required
def meeting_list(request):
    query = request.GET.get("q", "")
    status_filter = request.GET.get("status", "")
    selected_projects = [value for value in request.GET.getlist("project") if value]
    allowed_sorts = {"-created_at", "created_at", "title"}
    sort = request.GET.get("sort", "-created_at")
    if sort not in allowed_sorts:
        sort = "-created_at"
    date_from, date_to = _parse_meeting_list_date_range(request)
    date_from_value = date_from.isoformat() if date_from else ""
    date_to_value = date_to.isoformat() if date_to else ""
    date_filter_active = bool(date_from and date_to)

    meetings_qs = get_accessible_meetings(request.user).select_related(
        "project", "analysis_state"
    ).prefetch_related(
        asr_run_jobs_prefetch(),
        meeting_context_jobs_prefetch(),
        meeting_summaries_prefetch(),
    )

    if query:
        meetings_qs = meetings_qs.filter(
            Q(title__icontains=query) | Q(sample_id__icontains=query)
        )

    project_options = _meeting_project_filter_options(meetings_qs, selected_projects)
    valid_project_ids = {opt["value"] for opt in project_options}
    selected_projects = [value for value in selected_projects if value in valid_project_ids]
    if selected_projects:
        meetings_qs = meetings_qs.filter(project_id__in=selected_projects)

    day_counts = _meeting_day_counts(meetings_qs)
    if date_filter_active:
        meetings_qs = meetings_qs.filter(
            created_at__date__gte=date_from,
            created_at__date__lte=date_to,
        )

    # Chip counts on a clean QS (list annotations join mentions/speakers and inflate aggregates).
    chip_qs = get_accessible_meetings(request.user)
    if query:
        chip_qs = chip_qs.filter(Q(title__icontains=query) | Q(sample_id__icontains=query))
    if selected_projects:
        chip_qs = chip_qs.filter(project_id__in=selected_projects)
    if date_filter_active:
        chip_qs = chip_qs.filter(
            created_at__date__gte=date_from,
            created_at__date__lte=date_to,
        )
    chip_total = chip_qs.count()
    chip_needs_review = (
        chip_qs.filter(entitymention__needs_human_review=True).distinct().count()
    )
    status_counts = {
        choice.value: 0 for choice in MeetingAnalysisState.NerStatus
    }
    for row in chip_qs.values("analysis_state__ner_status").annotate(total=Count("id")):
        status = row["analysis_state__ner_status"] or MeetingAnalysisState.NerStatus.PENDING
        status_counts[status] = row["total"]
    chip_ner_done = status_counts[MeetingAnalysisState.NerStatus.DONE]
    chip_pending = status_counts[MeetingAnalysisState.NerStatus.PENDING]

    if status_filter:
        if status_filter == "needs_review":
            meetings_qs = meetings_qs.filter(entitymention__needs_human_review=True).distinct()
        elif status_filter == "ner_done":
            meetings_qs = meetings_qs.filter(
                analysis_state__ner_status=MeetingAnalysisState.NerStatus.DONE
            )
        elif status_filter == "pending":
            meetings_qs = meetings_qs.filter(
                analysis_state__ner_status=MeetingAnalysisState.NerStatus.PENDING
            )

    meetings_qs = meetings_qs.order_by(sort)

    # Pagination
    paginator = Paginator(meetings_qs, 10)
    page_number = request.GET.get("page")
    page_obj = paginator.get_page(page_number)

    # Fetch category counts for the visible meetings
    meeting_ids = [m.id for m in page_obj]
    _attach_meeting_list_counts(page_obj)
    category_counts_raw = (
        exclude_rejected_mentions(
            EntityMention.objects.filter(meeting_id__in=meeting_ids)
        )
        .values("meeting_id", "category")
        .annotate(count=Count("id"))
    )
    
    # Organize category counts by meeting_id
    category_counts = {}
    for item in category_counts_raw:
        m_id = item["meeting_id"]
        if m_id not in category_counts:
            category_counts[m_id] = []
        
        info = _get_cat_info(item["category"])
            
        category_counts[m_id].append({
            "category": item["category"],
            "label": info["label"],
            "count": item["count"]
        })

    # Add category counts and speaker ratio to meeting objects in the current page
    for meeting in page_obj:
        meeting.categories_breakdown = category_counts.get(meeting.id, [])
        meeting.speaker_unidentified_count = max(
            meeting.speaker_total - meeting.speaker_identified_count,
            0,
        )
        if meeting.speaker_total > 0:
            meeting.speaker_ratio = int((meeting.speaker_identified_count / meeting.speaker_total) * 100)
        else:
            meeting.speaker_ratio = 0
        meeting.can_edit = can_edit_meeting(request.user, meeting)
        annotate_meeting_asr_actions(request.user, meeting)
        annotate_meeting_context_list_chip(meeting)

    # Pagination / result-line count after status filter.
    total_meetings = meetings_qs.count()

    # Last processed
    last_processed = MeetingAnalysisState.objects.filter(
        meeting__in=get_accessible_meetings(request.user),
    ).order_by("-updated_at").first()

    list_qs = _meeting_list_qs(
        query=query,
        status=status_filter,
        sort=sort,
        projects=selected_projects,
        date_from=date_from_value,
        date_to=date_to_value,
    )
    clear_project_href = _meeting_list_qs(
        query=query,
        status=status_filter,
        sort=sort,
        date_from=date_from_value,
        date_to=date_to_value,
    )
    clear_date_href = _meeting_list_qs(
        query=query,
        status=status_filter,
        sort=sort,
        projects=selected_projects,
    )
    date_sort_href = _meeting_list_qs(
        query=query,
        status=status_filter,
        sort=_meeting_sort_toggle("created_at", sort, default_desc=True),
        projects=selected_projects,
        date_from=date_from_value,
        date_to=date_to_value,
    )
    date_sort_active = sort in {"created_at", "-created_at"}
    date_sort_direction = (
        "desc" if sort == "-created_at" else "asc" if sort == "created_at" else ""
    )
    calendar_initial = (
        date_from.isoformat()[:7]
        if date_from
        else timezone.localdate().isoformat()[:7]
    )

    return render(
        request,
        "meetings/list.html",
        {
            "meetings": page_obj,
            "total_meetings": total_meetings,
            "chip_total": chip_total,
            "chip_needs_review": chip_needs_review,
            "chip_ner_done": chip_ner_done,
            "chip_pending": chip_pending,
            "last_processed": last_processed,
            "query": query,
            "status_filter": status_filter,
            "sort": sort,
            "date_from": date_from,
            "date_to": date_to,
            "date_from_value": date_from_value,
            "date_to_value": date_to_value,
            "date_filter_active": date_filter_active,
            "day_counts": day_counts,
            "calendar_initial_month": calendar_initial,
            "selected_projects": selected_projects,
            "project_filter": {
                "param": "project",
                "options": project_options,
                "active": bool(selected_projects),
                "clear_href": clear_project_href,
            },
            "list_qs": list_qs,
            "clear_date_href": clear_date_href,
            "date_sort_href": date_sort_href,
            "date_sort_active": date_sort_active,
            "date_sort_direction": date_sort_direction,
            "all_status_href": _meeting_list_qs(
                query=query,
                sort=sort,
                projects=selected_projects,
                date_from=date_from_value,
                date_to=date_to_value,
            ),
            "needs_review_href": _meeting_list_qs(
                query=query,
                status="needs_review",
                sort=sort,
                projects=selected_projects,
                date_from=date_from_value,
                date_to=date_to_value,
            ),
            "ner_done_href": _meeting_list_qs(
                query=query,
                status="ner_done",
                sort=sort,
                projects=selected_projects,
                date_from=date_from_value,
                date_to=date_to_value,
            ),
            "pending_href": _meeting_list_qs(
                query=query,
                status="pending",
                sort=sort,
                projects=selected_projects,
                date_from=date_from_value,
                date_to=date_to_value,
            ),
        },
    )


def _get_cat_info(cat_label):
    return category_chip(cat_label)


def _entity_summary_job_categories(job) -> list[dict]:
    if job is None:
        return []
    raw_job_cats = (job.metadata or {}).get("categories") or []
    categories: list[dict] = []
    if isinstance(raw_job_cats, list):
        for cat in raw_job_cats:
            info = _get_cat_info(str(cat))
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


def _mention_entity_label(mention):
    if mention.entity_id and mention.entity:
        return mention.entity.canonical_name
    return mention.normalized_text or mention.mention_text or _("Unlinked Entity")


def _mention_entity_key(mention):
    """Stable panel/quotes key: same visible name+category collapses into one row.

    Linked and unlinked mentions with the same display label must share a key,
    otherwise Found Entities shows duplicates like "объем закупок" twice.
    """
    label = " ".join(_mention_entity_label(mention).casefold().split())
    return f"{mention.category}:{label}"


def _mention_occurrence_key(mention):
    """Identity of one transcript hit — ignores duplicate EntityMention rows."""
    text = " ".join((mention.mention_text or "").casefold().split())
    turn_id = str(mention.speaker_turn_id or "")
    if turn_id:
        return f"{mention.category}|{turn_id}|{text}"
    start = f"{mention.start_s:.3f}" if mention.start_s is not None else ""
    return f"{mention.category}|{start}|{text}|{mention.id}"


def _mention_dedupe_rank(mention):
    """Higher rank wins when multiple rows describe the same transcript hit.

    Linked dictionary rows can use a different display label than the raw
    surface form (e.g. «таблица» vs «таблицу»). Preferring linked rows keeps
    the Found Entities key aligned with entity_quotes after dedupe.
    """
    return (
        1 if mention.entity_id else 0,
        1 if (mention.normalized_text or "").strip() else 0,
        str(mention.id),
    )


def _iter_unique_mentions(mentions):
    best_by_key = {}
    order = []
    for mention in mentions:
        key = _mention_occurrence_key(mention)
        current = best_by_key.get(key)
        if current is None:
            best_by_key[key] = mention
            order.append(key)
            continue
        if _mention_dedupe_rank(mention) > _mention_dedupe_rank(current):
            best_by_key[key] = mention
    for key in order:
        yield best_by_key[key]


def _mention_chrono_key(mention):
    """Sort mentions by meeting timeline: time, then position in the turn text."""
    turn = mention.speaker_turn
    turn_start = turn.start_s if turn and turn.start_s is not None else float("inf")
    mention_start = mention.start_s if mention.start_s is not None else turn_start
    text = (turn.text if turn else "") or ""
    mention_text = mention.mention_text or ""
    if text and mention_text:
        pos = text.casefold().find(mention_text.casefold())
    else:
        pos = -1
    if pos < 0:
        pos = 10**9
    return (mention_start, turn_start, pos, str(mention.id))


def _mention_text_position(turn_text, mention, used_ranges):
    mention_text = mention.mention_text or ""
    if not mention_text:
        return None

    candidates = []
    start = turn_text.casefold().find(mention_text.casefold())
    while start != -1:
        candidates.append(start)
        start = turn_text.casefold().find(mention_text.casefold(), start + 1)
    if not candidates:
        return None

    if mention.start_s is not None and mention.speaker_turn and mention.speaker_turn.start_s is not None:
        duration = max(
            (mention.speaker_turn.end_s or mention.speaker_turn.start_s) - mention.speaker_turn.start_s,
            0.001,
        )
        relative_time = max(mention.start_s - mention.speaker_turn.start_s, 0)
        target = int((relative_time / duration) * max(len(turn_text), 1))
        candidates.sort(key=lambda item: abs(item - target))

    for start in candidates:
        end = start + len(mention_text)
        overlaps = any(start < used_end and end > used_start for used_start, used_end in used_ranges)
        if not overlaps:
            return start, end
    return None


def _unique_mentions_chrono(mentions):
    return sorted(_iter_unique_mentions(mentions), key=_mention_chrono_key)


def _speaker_meta(turn):
    if not turn or not turn.meeting_speaker:
        return {
            "name": _("Unknown speaker"),
            "initials": "U",
            "ava_class": "spk-a",
            "timestamp": None,
        }

    ms = turn.meeting_speaker
    speaker_obj = getattr(ms, "speaker", None)
    name = (speaker_obj.display_name if speaker_obj else None) or ms.local_label or _("Unknown speaker")
    initials = (ms.local_label or name or "U")[:2].upper()
    ava_classes = ("spk-a", "spk-b", "spk-c", "spk-d")
    seed = str(ms.id or name)
    ava_class = ava_classes[sum(ord(ch) for ch in seed) % len(ava_classes)]
    return {
        "name": name,
        "initials": initials,
        "ava_class": ava_class,
        "timestamp": turn.start_s,
    }


def _build_excerpt(text, mention_text, radius=32):
    """Return short before/match/after parts around the mention."""
    text = text or ""
    mention_text = mention_text or ""
    empty = {"before": "", "match": "", "after": "", "display": ""}
    if not text:
        return empty

    start = text.lower().find(mention_text.lower()) if mention_text else -1
    if start == -1:
        snippet = text[: radius * 2].strip()
        if len(text) > radius * 2:
            snippet = f"{snippet}..."
        return {"before": snippet, "match": "", "after": "", "display": snippet}

    end = start + len(mention_text)
    excerpt_start = max(start - radius, 0)
    excerpt_end = min(end + radius, len(text))
    before = text[excerpt_start:start].strip()
    match = text[start:end]
    after = text[end:excerpt_end].strip()
    if excerpt_start > 0:
        before = f"...{before}"
    if excerpt_end < len(text):
        after = f"{after}..."
    display = f"{before} {match} {after}".strip()
    return {"before": before, "match": match, "after": after, "display": display}


@login_required
def meeting_detail(request, meeting_id):
    meeting = get_object_or_404(
        get_accessible_meetings(request.user)
        .select_related("project", "analysis_state")
        .prefetch_related(
            ner_run_jobs_prefetch(),
            asr_run_jobs_prefetch(),
            meeting_context_jobs_prefetch(),
            meeting_summaries_prefetch(),
        ),
        id=meeting_id,
    )
    
    mention_filter = request.GET.get("mentions", "all")
    mentions_qs = exclude_rejected_mentions(
        EntityMention.objects.select_related("entity").order_by("start_s")
    )
    if mention_filter == "review":
        mentions_qs = mentions_qs.filter(needs_human_review=True)
    
    turns = (
        SpeakerTurn.objects.filter(meeting=meeting)
        .select_related("meeting_speaker", "meeting_speaker__speaker")
        .prefetch_related(Prefetch("entitymention_set", queryset=mentions_qs))
        .order_by("start_s", "source_turn_id")
    )
    
    # Process turns for inline mentions
    for turn in turns:
        turn.rendered_text = _render_inline_mentions(turn.text, turn.entitymention_set.all())

    ambiguous_by_turn = {}
    ambiguous_links = (
        SpeakerTurnSegment.objects.filter(
            speaker_turn__meeting=meeting,
            transcript_segment__speaker_second__gt="",
        )
        .select_related("speaker_turn", "transcript_segment")
        .order_by("speaker_turn__start_s", "position")
    )
    for link in ambiguous_links:
        ambiguous_by_turn.setdefault(link.speaker_turn_id, []).append(link.transcript_segment)
    for turn in turns:
        turn.ambiguous_segments = ambiguous_by_turn.get(turn.id, [])
        turn.ambiguous_count = len(turn.ambiguous_segments)

    category_counts_map = {}
    entities_by_key = {}
    unique_mentions = list(
        _iter_unique_mentions(
            mentions_qs.filter(meeting=meeting).select_related(
                "entity",
                "speaker_turn",
            )
        )
    )

    for mention in unique_mentions:
        cat = mention.category
        if cat not in category_counts_map:
            info = _get_cat_info(cat)
            try:
                display = EntityCategory(cat).label
            except ValueError:
                display = cat
            category_counts_map[cat] = {
                "category": cat,
                "label": info["label"],
                "display": display,
                "color": info["color"],
                "count": 0,
            }
        category_counts_map[cat]["count"] += 1

        key = _mention_entity_key(mention)
        if key not in entities_by_key:
            info = _get_cat_info(mention.category)
            entities_by_key[key] = {
                "entity_key": key,
                "entity_id": mention.entity_id,
                "display_name": _mention_entity_label(mention),
                "category": mention.category,
                "label": info["label"],
                "color": info["color"],
                "count": 0,
                "review_count": 0,
                "edit_mention_id": mention.id,
                "edit_needs_review": bool(mention.needs_human_review),
                "speaker_ids": set(),
                "speaker_counts": {},
                "speaker_review_counts": {},
            }
        elif mention.entity_id and not entities_by_key[key]["entity_id"]:
            # Prefer dictionary name when linked + unlinked mentions share a label.
            entities_by_key[key]["entity_id"] = mention.entity_id
            entities_by_key[key]["display_name"] = _mention_entity_label(mention)

        # Prefer a needs-review mention as the inline-editor entry point.
        if mention.needs_human_review and not entities_by_key[key]["edit_needs_review"]:
            entities_by_key[key]["edit_mention_id"] = mention.id
            entities_by_key[key]["edit_needs_review"] = True

        entities_by_key[key]["count"] += 1
        if mention.needs_human_review:
            entities_by_key[key]["review_count"] += 1

        speaker_id = mention.meeting_speaker_id or getattr(
            mention.speaker_turn, "meeting_speaker_id", None
        )
        if speaker_id:
            speaker_key = str(speaker_id)
            entities_by_key[key]["speaker_ids"].add(speaker_key)
            entities_by_key[key]["speaker_counts"][speaker_key] = (
                entities_by_key[key]["speaker_counts"].get(speaker_key, 0) + 1
            )
            if mention.needs_human_review:
                entities_by_key[key]["speaker_review_counts"][speaker_key] = (
                    entities_by_key[key]["speaker_review_counts"].get(speaker_key, 0) + 1
                )

    for ent in entities_by_key.values():
        ent["speaker_ids"] = sorted(ent["speaker_ids"])
        ent["speaker_counts_json"] = json.dumps(ent.pop("speaker_counts"))
        ent["speaker_review_counts_json"] = json.dumps(ent.pop("speaker_review_counts"))
        ent.pop("edit_needs_review", None)

    category_counts = sorted(
        category_counts_map.values(),
        key=lambda item: item["category"],
    )
    entities_list = sorted(
        entities_by_key.values(),
        key=lambda item: (-item["count"], item["display_name"].casefold()),
    )

    entity_ids = [ent["entity_id"] for ent in entities_list if ent.get("entity_id")]
    summaries_by_entity: dict = {}
    if entity_ids:
        summary_rows = (
            EntitySummary.objects.filter(meeting=meeting, entity_id__in=entity_ids)
            .select_related("entity", "meeting_speaker", "meeting_speaker__speaker")
            .order_by("id")
        )
        for row in summary_rows:
            summaries_by_entity.setdefault(row.entity_id, []).append(
                {
                    "speaker_label": _speaker_label(row.meeting_speaker),
                    "relation_type": row.relation_type or "",
                    "summary_text": _entity_summary_truncate(row.summary_text),
                }
            )
    for ent in entities_list:
        eid = ent.get("entity_id")
        ent["summaries"] = summaries_by_entity.get(eid, []) if eid else []

    review_mentions = sum(1 for m in unique_mentions if m.needs_human_review)
    speaker_total = meeting.meetingspeaker_set.count()
    speaker_identified_count = meeting.meetingspeaker_set.filter(
        is_identified=True,
    ).count()
    stats = {
        "total_mentions": len(unique_mentions),
        "review_mentions": review_mentions,
    }

    speaker_filters = []
    speaker_filter_index = {}
    for turn in turns:
        meeting_speaker = turn.meeting_speaker
        if not meeting_speaker:
            continue
        speaker_key = str(meeting_speaker.id)
        entry = speaker_filter_index.get(speaker_key)
        if entry is None:
            display_name = (
                meeting_speaker.speaker.display_name
                if meeting_speaker.speaker_id
                else (meeting_speaker.local_label or _("Unknown speaker"))
            )
            entry = {
                "id": meeting_speaker.id,
                "name": display_name,
                "turn_count": 0,
            }
            speaker_filter_index[speaker_key] = entry
            speaker_filters.append(entry)
        entry["turn_count"] += 1

    speaker_filters.sort(key=lambda item: item["name"].casefold())

    turn_count = turns.count()
    avg_turn_duration = 0
    if turn_count > 0:
        avg_turn_duration = meeting.duration_s / turn_count if meeting.duration_s else 0

    meeting.turn_count = turn_count
    annotate_meeting_asr_actions(request.user, meeting)
    annotate_meeting_ner_actions(request.user, meeting)
    suppress_ner_ctas_without_transcript(meeting)
    meeting_context_ui = annotate_meeting_context_ui(request.user, meeting)
    flash_unseen_meeting_context_job_error(request, meeting_context_ui)
    can_edit = can_edit_meeting(request.user, meeting)
    superseded_ner_run_count = count_superseded_ner_runs(meeting)
    ner_run_count = count_ner_run_history(meeting)

    ner_model_choices: tuple[str, ...] = ()
    ner_models_error = ""
    if meeting.show_live_ner_button:
        catalog = load_ner_model_catalog()
        ner_model_choices = catalog.models
        ner_models_error = catalog.error

    active_entity_summary_job = get_active_entity_summary_job_for_meeting(meeting)
    latest_entity_summary_job = get_latest_entity_summary_job_for_meeting(meeting)
    entity_summary_job_pollable = bool(
        active_entity_summary_job is not None
        and active_entity_summary_job.status
        in {
            active_entity_summary_job.Status.QUEUED,
            active_entity_summary_job.Status.RUNNING,
        }
    )
    entity_summary_report = _entity_summary_report_for_meeting(
        meeting,
        can_delete=can_edit,
    )
    entity_summary_available = entity_summary_lm_available() and bool(entities_list)
    entity_summary_model_choices: tuple[str, ...] = ()
    entity_summary_model_default = ""
    entity_summary_models_error = ""
    if can_edit and entity_summary_available and active_entity_summary_job is None:
        summary_catalog = load_entity_summary_model_catalog()
        entity_summary_model_choices = summary_catalog.models
        entity_summary_model_default = summary_catalog.default_model_id
        entity_summary_models_error = summary_catalog.error
    show_entity_summary_ctrl = bool(
        entity_summary_report
        or active_entity_summary_job is not None
        or (can_edit and entity_summary_available)
    )
    entity_summary_default_categories = set(DEFAULT_ENTITY_SUMMARY_CATEGORIES)
    entity_summary_job_categories = _entity_summary_job_categories(
        active_entity_summary_job
    )

    return render(
        request,
        "meetings/detail.html",
        {
            "meeting": meeting,
            "turns": turns,
            "category_counts": category_counts,
            "entity_category_choices": EntityCategory.choices,
            "entities_list": entities_list,
            "stats": stats,
            "avg_turn_duration": avg_turn_duration,
            "speaker_count": speaker_total,
            "speaker_identified_count": speaker_identified_count,
            "speaker_unidentified_count": max(
                speaker_total - speaker_identified_count,
                0,
            ),
            "turn_count": turn_count,
            "speaker_filters": speaker_filters,
            "mention_filter": mention_filter,
            "can_edit": can_edit,
            "can_run_ner": meeting.can_run_ner,
            "ner_action_label": meeting.ner_action_label,
            "live_ner_action_label": meeting.live_ner_action_label,
            "live_ner_confirm_message": meeting.live_ner_confirm_message,
            "live_ner_rerun_warning": meeting.live_ner_rerun_warning,
            "show_live_ner_button": meeting.show_live_ner_button,
            "ner_model_choices": ner_model_choices,
            "ner_models_error": ner_models_error,
            "has_active_ner_job": meeting.has_active_ner_job,
            "live_ner_job_status": meeting.live_ner_job_status,
            "live_ner_job_status_label": meeting.live_ner_job_status_label,
            "live_ner_job_error": meeting.live_ner_job_error,
            "ner_run_count": ner_run_count,
            "superseded_ner_run_count": superseded_ner_run_count,
            "can_run_asr": meeting.can_run_asr,
            "has_transcript": meeting.has_transcript,
            "show_asr_panel": meeting.show_asr_panel,
            "show_run_asr_button": meeting.show_run_asr_button,
            "asr_action_label": meeting.asr_action_label,
            "live_asr_confirm_message": meeting.live_asr_confirm_message,
            "has_active_asr_job": meeting.has_active_asr_job,
            "asr_job_status": meeting.asr_job_status,
            "asr_job_status_label": meeting.asr_job_status_label,
            "asr_job_error": meeting.asr_job_error,
            "asr_chip_label": meeting.asr_chip_label,
            "asr_chip_status": meeting.asr_chip_status,
            "asr_duration_sec": meeting.asr_duration_sec,
            "asr_duration_label": meeting.asr_duration_label,
            "asr_rtf": meeting.asr_rtf,
            "asr_rtf_label": meeting.asr_rtf_label,
            "asr_timing_label": meeting.asr_timing_label,
            "recent_events": EntityMentionEvent.objects.filter(
                mention__meeting=meeting,
            )
            .select_related("actor_user", "mention")
            .order_by("-created_at")[:10],
            "entity_normalize_available": cursor_cli_available() and bool(entities_list),
            "entity_normalize_report": _entity_normalize_report_for_meeting(meeting),
            "entity_summary_available": entity_summary_available,
            "entity_summary_report": entity_summary_report,
            "show_entity_summary_ctrl": show_entity_summary_ctrl,
            "entity_summary_default_categories": entity_summary_default_categories,
            "entity_summary_job_categories": entity_summary_job_categories,
            "active_entity_summary_job": active_entity_summary_job,
            "latest_entity_summary_job": latest_entity_summary_job,
            "has_active_entity_summary_job": active_entity_summary_job is not None,
            "entity_summary_job_pollable": entity_summary_job_pollable,
            "entity_summary_model_choices": entity_summary_model_choices,
            "entity_summary_model_default": entity_summary_model_default,
            "entity_summary_models_error": entity_summary_models_error,
            "meeting_context_ui": meeting_context_ui,
        },
    )


def _entity_normalize_report_for_meeting(meeting):
    try:
        metadata = meeting.analysis_state.metadata or {}
    except MeetingAnalysisState.DoesNotExist:
        return None
    return ui_report_from_audit(metadata.get("perplexity_normalize"))


def _entity_summary_report_for_meeting(meeting, *, can_delete: bool = False):
    try:
        metadata = meeting.analysis_state.metadata or {}
    except MeetingAnalysisState.DoesNotExist:
        metadata = {}
    report = entity_summary_ui_report_from_audit(metadata.get("entity_summary"))
    report = with_live_entity_summary_items(meeting, report)
    if not report:
        return None
    if not report.get("duration_sec") and not report.get("duration_label"):
        latest_job = (
            meeting.entity_summary_run_jobs.filter(status="succeeded")
            .order_by("-created_at")
            .first()
        )
        if latest_job:
            dur = (latest_job.metadata or {}).get("duration_sec")
            if dur is None and latest_job.started_at and latest_job.completed_at:
                from apps.meetings.formatting import wall_clock_duration_sec
                dur = wall_clock_duration_sec(latest_job.started_at, latest_job.completed_at)
            if dur is not None:
                from apps.meetings.formatting import format_duration_label
                report = {
                    **report,
                    "duration_sec": float(dur),
                    "duration_label": format_duration_label(dur),
                }
    if can_delete:
        report = {
            **report,
            "delete_url": reverse(
                "analysis:delete_entity_summaries",
                args=[meeting.id],
            ),
        }
    return report


UI_CURSOR_CLI_TIMEOUT_SEC = 120.0


@login_required
def normalize_entities_perplexity(request, meeting_id):
    """POST: run Cursor CLI entity-name normalize + apply for this meeting."""
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project"),
        id=meeting_id,
    )
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    if not cursor_cli_available():
        messages.error(
            request,
            "Cursor Agent CLI not found. Install: "
            "curl https://cursor.com/install -fsS | bash "
            "and ensure ~/.local/bin is on PATH (then restart runserver).",
        )
        return redirect(reverse("meetings:detail", args=[meeting.id]))

    try:
        provider = CursorCliProvider(timeout_sec=UI_CURSOR_CLI_TIMEOUT_SEC)
        result = run_meeting_entity_normalize(
            meeting,
            apply=True,
            provider=provider,
        )
    except CursorCliConfigError as exc:
        messages.error(request, str(exc))
        return redirect(reverse("meetings:detail", args=[meeting.id]))
    except Exception as exc:  # noqa: BLE001 — surface timeout/config/CLI as flash
        messages.error(request, _("Cursor CLI failed: {exc}").format(exc=exc))
        return redirect(reverse("meetings:detail", args=[meeting.id]))

    if not result.ok:
        detail = result.error or "validation failed"
        if result.issues:
            detail = f"{detail} ({'; '.join(result.issues[:3])})"
        messages.error(request, _("Entity normalize rejected: {detail}").format(detail=detail))
        return redirect(reverse("meetings:detail", args=[meeting.id]))

    if result.entity_count == 0:
        messages.info(request, _("No entities to normalize for this meeting."))
    else:
        report = build_normalize_ui_report(
            response_items=result.response_items,
            apply=result.apply,
            entity_count=result.entity_count,
        )
        request.session[ENTITY_NORMALIZE_REPORT_SESSION_KEY] = report
        messages.success(
            request,
            _("{renamed} names updated, {merged} merged ({count} entities checked).").format(
                renamed=result.renamed,
                merged=result.merged,
                count=result.entity_count,
            ),
            extra_tags=ENTITY_NORMALIZE_REPORT_TAG,
        )
    return redirect(reverse("meetings:detail", args=[meeting.id]))


@login_required
def start_meeting_asr(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project"),
        id=meeting_id,
    )
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    fallback = f"{reverse('meetings:detail', args=[meeting.id])}#asr-ctrl"
    redirect_to = _safe_redirect_target(request, fallback)

    if not (meeting.audio_file_path or "").strip():
        messages.error(
            request,
            _("Upload audio before running ASR."),
            extra_tags=ASR_CTRL_MESSAGE_TAG,
        )
        return redirect(redirect_to)

    job, created = create_queued_asr_job_for_meeting(
        meeting,
        requested_by=request.user,
    )
    if created:
        messages.success(
            request,
            _("ASR job queued for {title}. The background worker will run it.").format(
                title=meeting.title
            ),
            extra_tags=ASR_CTRL_MESSAGE_TAG,
        )
    else:
        status_label = job.get_status_display().lower()
        messages.info(
            request,
            _("ASR is already {status} for this meeting.").format(status=status_label),
            extra_tags=ASR_CTRL_MESSAGE_TAG,
        )
    return redirect(redirect_to)


@login_required
def meeting_asr_status(request, meeting_id):
    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project"),
        id=meeting_id,
    )
    annotate_meeting_asr_actions(request.user, meeting)
    response = render(
        request,
        "meetings/partials/asr_job_status.html",
        {"meeting": meeting},
    )
    return maybe_hx_refresh(
        request,
        response,
        pollable=bool(getattr(meeting, "asr_job_pollable", False)),
    )


@login_required
def meeting_speakers(request, meeting_id):
    meeting = get_object_or_404(
        get_accessible_meetings(request.user).select_related("project"),
        id=meeting_id,
    )

    if request.method == "POST":
        if not can_edit_meeting(request.user, meeting):
            raise PermissionDenied
        meeting_speaker = get_object_or_404(
            MeetingSpeaker,
            id=request.POST.get("meeting_speaker_id"),
            meeting=meeting,
        )
        action = request.POST.get("action", "assign")

        if action == "clear":
            meeting_speaker.speaker = None
            meeting_speaker.project_membership = None
            meeting_speaker.is_identified = False
            meeting_speaker.save(
                update_fields=["speaker", "project_membership", "is_identified"]
            )
            messages.success(request, _("Cleared {label}.").format(label=meeting_speaker.local_label))
            return redirect("meetings:speakers", meeting_id=meeting.id)

        if action != "assign":
            return HttpResponseBadRequest(_("Unsupported speaker action"))

        try:
            speaker, renamed_from = _resolve_speaker_assignment(request.POST, meeting)
        except ValueError as exc:
            messages.error(request, str(exc))
            return redirect("meetings:speakers", meeting_id=meeting.id)
        if not speaker:
            messages.error(request, _("Select a speaker, user, or enter a display name."))
            return redirect("meetings:speakers", meeting_id=meeting.id)

        membership = _resolve_project_membership(request.POST, meeting)
        previous_membership = meeting_speaker.project_membership
        if membership and membership.speaker_id != speaker.id:
            membership.speaker = speaker
            membership.save(update_fields=["speaker"])
        elif (
            membership is None
            and previous_membership is not None
            and previous_membership.speaker_id == speaker.id
        ):
            previous_membership.speaker = None
            previous_membership.save(update_fields=["speaker"])

        meeting_speaker.speaker = speaker
        meeting_speaker.project_membership = membership
        meeting_speaker.is_identified = True
        meeting_speaker.save(
            update_fields=["speaker", "project_membership", "is_identified"]
        )
        if renamed_from:
            messages.success(
                request,
                _(
                    "Renamed speaker “{old}” → “{new}” "
                    "and identified {local}."
                ).format(
                    old=renamed_from,
                    new=speaker.display_name,
                    local=meeting_speaker.local_label,
                ),
            )
        else:
            messages.success(
                request,
                _("Identified {local} as {name}.").format(
                    local=meeting_speaker.local_label,
                    name=speaker.display_name,
                ),
            )
        return redirect("meetings:speakers", meeting_id=meeting.id)

    meeting_speakers_qs = (
        MeetingSpeaker.objects.filter(meeting=meeting)
        .select_related("speaker", "speaker__user", "project_membership", "project_membership__user")
        .annotate(
            turn_count=Count("speakerturn", distinct=True),
            mention_count=Count("entitymention", distinct=True),
        )
        .order_by("local_label")
    )
    ensure_audio_samples(meeting)
    ensure_resolved_meeting_audio_path(meeting)
    samples_by_speaker = {}
    for sample in SpeakerAudioSample.objects.filter(
        meeting_speaker__meeting=meeting,
    ).order_by("meeting_speaker_id", "-is_centroid_example", "start_s"):
        samples_by_speaker.setdefault(sample.meeting_speaker_id, []).append(sample)
    for meeting_speaker in meeting_speakers_qs:
        meeting_speaker.audio_samples = samples_by_speaker.get(
            meeting_speaker.id,
            [],
        )
        meeting_speaker.ambiguous_segments = []

    speakers_by_id = {meeting_speaker.id: meeting_speaker for meeting_speaker in meeting_speakers_qs}
    for link in (
        SpeakerTurnSegment.objects.filter(
            speaker_turn__meeting=meeting,
            transcript_segment__speaker_second__gt="",
        )
        .select_related("transcript_segment", "speaker_turn__meeting_speaker")
        .order_by("speaker_turn__meeting_speaker__local_label", "transcript_segment__start_s")
    ):
        meeting_speaker = speakers_by_id.get(link.speaker_turn.meeting_speaker_id)
        if meeting_speaker:
            segment = link.transcript_segment
            segment.link_turn_id = link.speaker_turn_id
            meeting_speaker.ambiguous_segments.append(segment)

    speakers = Speaker.objects.filter(project=meeting.project).order_by("display_name")
    memberships = (
        ProjectMembership.objects.filter(project=meeting.project)
        .select_related("user", "speaker")
        .order_by("display_name", "user__email")
    )
    users = get_user_model().objects.filter(
        projectmembership__project=meeting.project,
    ).distinct().order_by("email")

    return render(
        request,
        "meetings/speakers.html",
        {
            "meeting": meeting,
            "meeting_speakers": meeting_speakers_qs,
            "speakers": speakers,
            "memberships": memberships,
            "users": users,
            "can_edit": can_edit_meeting(request.user, meeting),
            "meeting_has_playable_audio": meeting_audio_is_playable(meeting),
        },
    )


def _export_attachment(content: str, *, filename: str, export_format: str) -> HttpResponse:
    content_types = {
        "jsonl": "application/x-ndjson; charset=utf-8",
        "csv": "text/csv; charset=utf-8",
        "txt": "text/plain; charset=utf-8",
    }
    if export_format not in content_types:
        raise ValueError(f"Unsupported export format: {export_format}")
    response = HttpResponse(content, content_type=content_types[export_format])
    response["Content-Disposition"] = f'attachment; filename="{filename}"'
    return response


@login_required
def meeting_export(request, meeting_id):
    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    export_format = request.GET.get("format", "jsonl")
    kind = (request.GET.get("kind") or "entities").strip().lower()

    if kind == "transcript":
        try:
            rows = speaker_turn_export_rows(meeting)
            content = render_transcript_export(rows, export_format)
        except ValueError as exc:
            return HttpResponseBadRequest(str(exc))
        if not rows:
            messages.warning(request, _("No transcript to export. Run ASR first."))
            return redirect("meetings:detail", meeting_id)
        filename = f"{meeting.sample_id or meeting.id}-transcript.{export_format}"
        return _export_attachment(content, filename=filename, export_format=export_format)

    if kind != "entities":
        return HttpResponseBadRequest(f"Unsupported export kind: {kind}")

    scope = request.GET.get("scope", "approved")
    try:
        mentions = build_entity_export_queryset(meeting=meeting, scope=scope)
        rows = list(entity_export_rows(mentions))
        content = render_entity_export(rows, export_format)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))

    if not rows:
        messages.warning(
            request,
            _(
                "No mentions to export for this scope. Run NER first, approve mentions, "
                "or use Non rejected / All on the meetings list."
            ),
        )
        return redirect("meetings:detail", meeting_id)

    filename = f"{meeting.sample_id or meeting.id}-entities-{scope}.{export_format}"
    return _export_attachment(content, filename=filename, export_format=export_format)


@login_required
def bulk_export(request):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting_ids = request.POST.getlist("meeting_ids")
    if not meeting_ids:
        messages.warning(request, _("Select at least one meeting to export."))
        return redirect("meetings:list")

    export_format = request.POST.get("format", "jsonl")
    scope = request.POST.get("scope", "approved")
    accessible_ids = list(
        get_accessible_meetings(request.user)
        .filter(id__in=meeting_ids)
        .values_list("id", flat=True)
    )
    if not accessible_ids:
        raise PermissionDenied

    try:
        mentions = build_entity_export_queryset(meeting_ids=accessible_ids, scope=scope)
        rows = list(entity_export_rows(mentions))
        content = render_entity_export(rows, export_format)
    except ValueError as exc:
        return HttpResponseBadRequest(str(exc))

    if not rows:
        messages.warning(
            request,
            _(
                "No mentions to export for this scope. Run NER first, or choose "
                "Non rejected / All."
            ),
        )
        return redirect("meetings:list")

    return _export_attachment(
        content,
        filename=f"meetings-entities-{scope}.{export_format}",
        export_format=export_format,
    )


@login_required
def meeting_rename(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    fallback = reverse("meetings:detail", args=[meeting.id])
    redirect_to = _safe_redirect_target(request, fallback)

    try:
        apply_meeting_rename(meeting, request.POST.get("title", ""))
    except MeetingRenameError as exc:
        messages.error(request, str(exc))
        return redirect(redirect_to)

    messages.success(request, _('Renamed meeting to "{title}".').format(title=meeting.title))
    return redirect(redirect_to)


@login_required
def meeting_delete(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    title = meeting.title
    destroy_meeting(meeting)
    messages.success(request, _('Deleted meeting "{title}".').format(title=title))
    return redirect("meetings:list")


@login_required
def bulk_delete(request):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting_ids = request.POST.getlist("meeting_ids")
    if not meeting_ids:
        messages.warning(request, _("Select at least one meeting to delete."))
        return redirect("meetings:list")

    accessible = list(get_accessible_meetings(request.user).filter(id__in=meeting_ids))
    if not accessible:
        raise PermissionDenied

    editable = [m for m in accessible if can_edit_meeting(request.user, m)]
    if not editable:
        raise PermissionDenied

    count = len(editable)
    single_title = editable[0].title if count == 1 else None
    for meeting in editable:
        destroy_meeting(meeting)

    if count == 1:
        messages.success(request, _('Deleted meeting "{title}".').format(title=single_title))
    else:
        messages.success(
            request,
            ngettext(
                "Deleted {count} meeting.",
                "Deleted {count} meetings.",
                count,
            ).format(count=count),
        )
    return redirect("meetings:list")


@login_required
def trigger_analytics(request, meeting_id):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])

    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    if not can_edit_meeting(request.user, meeting):
        raise PermissionDenied

    action = request.POST.get("action", "summaries")
    if action == "contradictions":
        messages.error(request, _("This analytics action is not available."))
        return redirect(reverse("meetings:detail", args=[meeting.id]))

    # EntitySummary LLM path: queue DB job (ADR-009 UI wave 2).
    job, created = create_queued_entity_summary_job_for_meeting(
        meeting,
        requested_by=request.user,
    )
    if created:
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
    return redirect(reverse("meetings:detail", args=[meeting.id]))


def _resolve_project_membership(data, meeting, user=None):
    membership_id = data.get("project_membership_id")
    if membership_id:
        return ProjectMembership.objects.filter(
            id=membership_id,
            project=meeting.project,
        ).first()
    user = user or _resolve_user(data)
    if not user:
        return None
    return ProjectMembership.objects.filter(
        project=meeting.project,
        user=user,
    ).first()


def _rename_project_speaker(speaker, new_name: str) -> str | None:
    """
    Rename a project-level Speaker in place.

    Returns the previous display_name when changed, else None.
    Raises ValueError on empty name or uniqueness conflict within the project.
    """
    resolved = (new_name or "").strip()
    if not resolved:
        raise ValueError(_("Speaker name is required."))
    if resolved == speaker.display_name:
        return None
    conflict = (
        Speaker.objects.filter(
            project=speaker.project,
            display_name=resolved,
        )
        .exclude(id=speaker.id)
        .exists()
    )
    if conflict:
        raise ValueError(
            _('A project speaker named “{name}” already exists.').format(name=resolved)
        )
    previous = speaker.display_name
    speaker.display_name = resolved
    speaker.save(update_fields=["display_name"])
    return previous


def _resolve_speaker_assignment(data, meeting):
    """
    Resolve the project-level Speaker to assign.

    Returns (speaker, renamed_from) where renamed_from is the previous
    display_name when an existing speaker was renamed, else None.
    """
    membership = _resolve_project_membership(data, meeting)
    user = _resolve_user(data)
    display_name = (data.get("display_name") or "").strip()
    speaker_id = data.get("speaker_id")

    if speaker_id:
        speaker = Speaker.objects.filter(id=speaker_id, project=meeting.project).first()
        if speaker:
            renamed_from = None
            if display_name and display_name != speaker.display_name:
                renamed_from = _rename_project_speaker(speaker, display_name)
            return _maybe_update_speaker_user(speaker, data, user=user), renamed_from

    if membership and membership.speaker:
        return membership.speaker, None

    if display_name:
        speaker, created = Speaker.objects.get_or_create(
            project=meeting.project,
            display_name=display_name,
            defaults={"user": user, "is_internal": bool(user)},
        )
        if not created:
            _maybe_update_speaker_user(speaker, data, user=user)
        return speaker, None

    if user:
        display_name = user.get_full_name() or user.email
    if not display_name and membership:
        display_name = membership.display_name or membership.user.email
        user = membership.user
    if not display_name:
        return None, None

    speaker, created = Speaker.objects.get_or_create(
        project=meeting.project,
        display_name=display_name,
        defaults={"user": user, "is_internal": bool(user)},
    )
    if not created:
        _maybe_update_speaker_user(speaker, data, user=user)
    return speaker, None


def _resolve_user(data):
    user_id = data.get("user_id")
    if not user_id:
        return None
    return get_user_model().objects.filter(id=user_id).first()


def _maybe_update_speaker_user(speaker, data, user=None):
    # Empty user_id in the form means unlink; form is source of truth.
    if "user_id" in data and not (data.get("user_id") or "").strip():
        if speaker.user_id is not None:
            speaker.user = None
            speaker.save(update_fields=["user"])
        return speaker
    user = user or _resolve_user(data)
    if user and speaker.user_id != user.id:
        speaker.user = user
        speaker.save(update_fields=["user"])
    return speaker


@login_required
def entity_quotes(request, meeting_id):
    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    entity_key = request.GET.get("entity_key", "")
    if not entity_key:
        return render(
            request,
            "meetings/partials/quotes_panel.html",
            {
                "meeting": meeting,
                "quotes": [],
                "entity_name": _("Entity"),
                "empty_message": _("No transcript quotes found for this entity."),
            },
        )

    mentions = exclude_rejected_mentions(
        EntityMention.objects.filter(meeting=meeting).select_related(
            "entity",
            "speaker_turn",
            "speaker_turn__meeting_speaker",
            "speaker_turn__meeting_speaker__speaker",
        )
    )

    quotes = []
    entity_name = _("Entity")
    category_label = ""
    for mention in _unique_mentions_chrono(mentions):
        if _mention_entity_key(mention) != entity_key:
            continue

        entity_name = _mention_entity_label(mention)
        category_label = mention.get_category_display()
        quotes.append(_quote_from_mention(mention))

    return render(
        request,
        "meetings/partials/quotes_panel.html",
        {
            "meeting": meeting,
            "quotes": quotes,
            "entity_name": entity_name,
            "category_label": category_label,
            "empty_message": _("No transcript quotes found for this entity."),
        },
    )


@login_required
def speaker_sample_audio(request, meeting_id, meeting_speaker_id, sample_id):
    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    meeting_speaker = get_object_or_404(
        MeetingSpeaker,
        id=meeting_speaker_id,
        meeting=meeting,
    )
    sample = get_object_or_404(
        SpeakerAudioSample,
        id=sample_id,
        meeting_speaker=meeting_speaker,
    )
    try:
        payload, content_type = slice_meeting_audio_clip(
            meeting,
            start_s=sample.start_s,
            end_s=sample.end_s,
        )
    except FileNotFoundError as exc:
        raise Http404(_("Meeting audio is not available")) from exc
    except ValueError as exc:
        raise Http404(_("Invalid audio sample window")) from exc

    response = HttpResponse(payload, content_type=content_type)
    response["Content-Disposition"] = (
        f'inline; filename="speaker-sample-{sample.id}.wav"'
    )
    response["Accept-Ranges"] = "bytes"
    return response


@login_required
def speaker_quotes(request, meeting_id, meeting_speaker_id):
    meeting = get_object_or_404(get_accessible_meetings(request.user), id=meeting_id)
    meeting_speaker = get_object_or_404(
        MeetingSpeaker.objects.select_related("speaker"),
        id=meeting_speaker_id,
        meeting=meeting,
    )

    mentions = exclude_rejected_mentions(
        EntityMention.objects.filter(
            meeting=meeting,
            meeting_speaker=meeting_speaker,
        ).select_related(
            "entity",
            "speaker_turn",
            "speaker_turn__meeting_speaker",
            "speaker_turn__meeting_speaker__speaker",
            "meeting_speaker",
            "meeting_speaker__speaker",
        )
    )

    quotes = [
        _quote_from_mention(mention)
        for mention in _unique_mentions_chrono(mentions)
    ]
    speaker_name = (
        meeting_speaker.speaker.display_name
        if meeting_speaker.speaker_id
        else None
    ) or meeting_speaker.local_label or _("Unknown speaker")

    return render(
        request,
        "meetings/partials/quotes_panel.html",
        {
            "meeting": meeting,
            "quotes": quotes,
            "entity_name": speaker_name,
            "category_label": _("Named entities"),
            "empty_message": _("No named-entity quotes found for this speaker."),
        },
    )


def _quote_from_mention(mention):
    turn = mention.speaker_turn
    speaker = _speaker_meta(turn)
    if mention.start_s is not None:
        speaker["timestamp"] = mention.start_s
    excerpt = _build_excerpt(
        turn.text if turn else mention.context_evidence,
        mention.mention_text,
    )
    return {
        "mention": mention,
        "turn": turn,
        "speaker": speaker["name"],
        "speaker_initials": speaker["initials"],
        "speaker_ava_class": speaker["ava_class"],
        "timestamp": speaker["timestamp"],
        "excerpt": excerpt["display"],
        "excerpt_before": excerpt["before"],
        "excerpt_match": excerpt["match"],
        "excerpt_after": excerpt["after"],
    }


def _render_inline_mentions(text, mentions, active_mention_id=None):
    text = text or ""
    if not mentions:
        return conditional_escape(text)
    
    sorted_mentions = sorted(mentions, key=lambda m: len(m.mention_text), reverse=True)
    used_ranges = []
    mention_ranges = []

    for mention in sorted_mentions:
        mention_text = mention.mention_text or ""
        if not mention_text:
            continue

        position = _mention_text_position(text, mention, used_ranges)
        if position:
            start, end = position
            used_ranges.append((start, end))
            mention_ranges.append((start, end, mention))

    if not mention_ranges:
        return conditional_escape(text)

    mention_ranges.sort(key=lambda item: item[0])
    rendered_parts = []
    cursor = 0
    for start, end, mention in mention_ranges:
        rendered_parts.append(conditional_escape(text[cursor:start]))
        info = _get_cat_info(mention.category)
        color = info["color"]
        speaker_id = mention.meeting_speaker_id or getattr(
            mention.speaker_turn, "meeting_speaker_id", None
        )
        rendered_parts.append(
            format_html(
                '<span class="men{}" style="background:color-mix(in oklch,var(--{}) 15%,transparent);color:var(--{});border-color:color-mix(in oklch,var(--{}) 30%,transparent)"{} title="{}" data-mention-id="{}" data-entity-key="{}" data-category="{}" data-needs-review="{}" data-is-gold="{}" data-meeting-speaker-id="{}">{}</span>',
                " editing-active" if mention.id == active_mention_id else "",
                color,
                color,
                color,
                mark_safe(' id="target-mention"') if mention.id == active_mention_id else "",
                f"{mention.normalized_text or mention.mention_text} · {mention.get_category_display()} · {mention.pipeline_version or 'manual'} · {'gold' if mention.is_gold else 'draft'}",
                mention.id,
                _mention_entity_key(mention),
                mention.category,
                "true" if mention.needs_human_review else "false",
                "true" if mention.is_gold else "false",
                speaker_id or "",
                text[start:end],
            )
        )
        cursor = end

    rendered_parts.append(conditional_escape(text[cursor:]))
    return mark_safe("".join(str(part) for part in rendered_parts))
