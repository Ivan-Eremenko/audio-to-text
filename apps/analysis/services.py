import re

from django.db.models import Count, Min, Q
from django.utils import timezone

from apps.analysis.models import (
    ContradictionCandidate,
    EntityDictionary,
    EntityMention,
    EntitySummary,
    MeetingAnalysisState,
    MeetingSummary,
    NerRunHistory,
)

ML_EXPORT_READY_STATUSES = {
    MeetingAnalysisState.NerStatus.DONE,
    MeetingAnalysisState.NerStatus.REVIEW,
}

SAFE_ERROR_MESSAGE_MAX_LEN = 240
_ABS_PATH_RE = re.compile(
    r"(?:/(?:Users|home|var|tmp|opt|private)[^\s'\"]+)"
    r"|(?:[A-Za-z]:\\[^\s'\"]+)"
)


def get_or_create_analysis_state(meeting):
    state, _ = MeetingAnalysisState.objects.get_or_create(meeting=meeting)
    return state


def _merge_metadata(state, metadata=None, **extra):
    merged = {**(state.metadata or {})}
    if metadata:
        merged.update(metadata)
    if extra:
        merged.update(extra)
    return merged


def exclude_rejected_mentions(queryset):
    """Restrict a mention queryset to active (non-rejected) rows."""
    return queryset.exclude(
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )


def active_review_mentions_exist(meeting):
    return (
        exclude_rejected_mentions(
            EntityMention.objects.filter(
                meeting=meeting,
                needs_human_review=True,
            )
        ).exists()
    )


def active_non_rejected_mentions_exist(meeting):
    return exclude_rejected_mentions(
        EntityMention.objects.filter(meeting=meeting)
    ).exists()


def mark_ner_pending_for_transcript_import(
    meeting,
    reason="transcript_import",
    metadata=None,
):
    """Reset analysis state after transcript import / force reimport."""
    state = get_or_create_analysis_state(meeting)
    now = timezone.now()
    state.ner_status = MeetingAnalysisState.NerStatus.PENDING
    state.started_at = None
    state.completed_at = None
    state.last_processed_at = None
    state.error_code = ""
    state.error_message = ""
    state.metadata = _merge_metadata(
        state,
        metadata,
        reset_reason=reason,
        last_transcript_import_at=now.isoformat(),
    )
    state.save(
        update_fields=[
            "ner_status",
            "started_at",
            "completed_at",
            "last_processed_at",
            "error_code",
            "error_message",
            "metadata",
            "updated_at",
        ]
    )
    return state


def reset_analysis_state_for_import(meeting):
    """Backward-compatible alias used by transcript import."""
    return mark_ner_pending_for_transcript_import(meeting)


def mark_ner_running(
    meeting,
    *,
    pipeline_version,
    model_id="",
    review_threshold=0.7,
    metadata=None,
):
    state = get_or_create_analysis_state(meeting)
    state.ner_status = MeetingAnalysisState.NerStatus.RUNNING
    state.pipeline_version = pipeline_version or ""
    state.model_id = model_id or ""
    state.review_threshold = review_threshold
    state.started_at = timezone.now()
    state.completed_at = None
    state.error_code = ""
    state.error_message = ""
    state.metadata = _merge_metadata(
        state,
        metadata,
        latest_pipeline_version=pipeline_version or "",
    )
    state.save(
        update_fields=[
            "ner_status",
            "pipeline_version",
            "model_id",
            "review_threshold",
            "started_at",
            "completed_at",
            "error_code",
            "error_message",
            "metadata",
            "updated_at",
        ]
    )
    return state


def sanitize_ner_error_message(message, *, max_length=SAFE_ERROR_MESSAGE_MAX_LEN):
    """Return a short, user-safe error string for Pipeline/UI display."""
    text = " ".join(str(message or "").split()).strip()
    if not text:
        return "NER import failed."
    text = _ABS_PATH_RE.sub("[path]", text)
    if len(text) > max_length:
        text = text[: max_length - 1] + "…"
    return text


def mark_ner_failed(meeting, exc_or_code, message=None, metadata=None):
    state = get_or_create_analysis_state(meeting)
    now = timezone.now()
    if isinstance(exc_or_code, BaseException):
        error_code = exc_or_code.__class__.__name__
        raw_message = message if message is not None else str(exc_or_code)
    else:
        error_code = str(exc_or_code or "NER_FAILED")
        raw_message = message or error_code
    error_message = sanitize_ner_error_message(raw_message)
    state.ner_status = MeetingAnalysisState.NerStatus.ERROR
    state.completed_at = now
    state.last_processed_at = now
    state.error_code = error_code
    state.error_message = error_message
    state.metadata = _merge_metadata(
        state,
        metadata,
        last_error_at=now.isoformat(),
        raw_error_message=str(raw_message)[:2000],
    )
    state.save(
        update_fields=[
            "ner_status",
            "completed_at",
            "last_processed_at",
            "error_code",
            "error_message",
            "metadata",
            "updated_at",
        ]
    )
    return state


def _superseded_ner_run_batches(meeting) -> dict:
    """
    Group legacy soft-superseded non-gold mentions by ``superseded_by_reimport_at``.

    Used by ``prune_superseded_ner_history`` to materialize NerRunHistory from
    data created before hard-delete supersede. Human rejects (no stamp) are
    excluded. Returns
    ``{stamp: {"mention_count", "run_at", "pipeline_version", "model_id", "duration_sec"}}``.
    """
    rows = (
        EntityMention.objects.filter(
            meeting=meeting,
            is_gold=False,
            adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
        )
        .exclude(raw_payload=None)
        .values_list("created_at", "pipeline_version", "model_id", "raw_payload")
    )
    batches = {}
    for created_at, pipeline_version, model_id, payload in rows:
        if not isinstance(payload, dict):
            continue
        stamp = payload.get("superseded_by_reimport_at")
        if not stamp:
            continue
        entry = batches.get(stamp)
        duration_sec = payload.get("run_duration_sec")
        if entry is None:
            batches[stamp] = {
                "mention_count": 1,
                "run_at": created_at,
                "pipeline_version": pipeline_version or "",
                "model_id": model_id or "",
                "duration_sec": duration_sec,
                "reason": payload.get("superseded_reason") or "",
            }
            continue
        entry["mention_count"] += 1
        if created_at and (entry["run_at"] is None or created_at < entry["run_at"]):
            entry["run_at"] = created_at
        if not entry["pipeline_version"] and pipeline_version:
            entry["pipeline_version"] = pipeline_version
        if not entry["model_id"] and model_id:
            entry["model_id"] = model_id
        if entry.get("duration_sec") is None and duration_sec is not None:
            entry["duration_sec"] = duration_sec
        if not entry.get("reason") and payload.get("superseded_reason"):
            entry["reason"] = payload.get("superseded_reason") or ""
    return batches


def count_superseded_ner_runs(meeting) -> int:
    """Count compact NerRunHistory rows for superseded (non-active) NER runs."""
    return NerRunHistory.objects.filter(meeting=meeting).count()


def count_ner_run_history(meeting) -> int:
    """
    Active run (0|1) plus superseded NerRunHistory rows for the meeting.

    Used to gate the NER runs chip: hide when there is no run history yet.
    """
    has_active = exclude_rejected_mentions(
        EntityMention.objects.filter(meeting=meeting)
    ).exists()
    return (1 if has_active else 0) + count_superseded_ner_runs(meeting)


def delete_orphan_dictionary_entities(*, project=None) -> int:
    """
    Hard-delete EntityDictionary rows with zero active (non-rejected) mentions.

    When ``project`` is set, deletes that project's orphans plus global orphans
    (0 active mentions anywhere). When unset, deletes all such orphans.
    """
    orphans = EntityDictionary.objects.annotate(
        active_mention_count=Count(
            "mentions",
            filter=~Q(
                mentions__adjudication_status=EntityMention.AdjudicationStatus.REJECTED
            ),
        )
    ).filter(active_mention_count=0)
    if project is not None:
        orphans = orphans.filter(Q(project=project) | Q(project__isnull=True))
    orphan_ids = list(orphans.values_list("id", flat=True))
    if not orphan_ids:
        return 0
    deleted, _ = EntityDictionary.objects.filter(id__in=orphan_ids).delete()
    return deleted


def _soft_superseded_mention_ids(*, meeting_ids=None) -> list:
    """Non-gold rejected mentions stamped with ``superseded_by_reimport_at``."""
    qs = EntityMention.objects.filter(
        is_gold=False,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    ).exclude(raw_payload=None)
    if meeting_ids is not None:
        qs = qs.filter(meeting_id__in=meeting_ids)
    ids = []
    for mention_id, payload in qs.values_list("id", "raw_payload"):
        if isinstance(payload, dict) and payload.get("superseded_by_reimport_at"):
            ids.append(mention_id)
    return ids


def materialize_ner_run_history_for_meeting(meeting) -> int:
    """
    Insert NerRunHistory rows from legacy soft-superseded mention batches.

    Idempotent on (meeting, run_at, pipeline_version). Returns rows created.
    """
    created = 0
    for entry in _superseded_ner_run_batches(meeting).values():
        run_at = entry.get("run_at")
        if run_at is None:
            continue
        pipeline_version = entry.get("pipeline_version") or ""
        _, was_created = NerRunHistory.objects.get_or_create(
            meeting=meeting,
            run_at=run_at,
            pipeline_version=pipeline_version,
            defaults={
                "model_id": entry.get("model_id") or "",
                "mention_count": int(entry.get("mention_count") or 0),
                "duration_sec": _coerce_duration_sec(entry.get("duration_sec")),
                "reason": entry.get("reason") or "",
            },
        )
        if was_created:
            created += 1
    return created


def delete_soft_superseded_mentions(*, meeting=None, meeting_ids=None) -> int:
    """
    Hard-delete non-gold rejected mentions stamped with superseded_by_reimport_at.

    Human rejects (no stamp) and gold rows are preserved.
    """
    if meeting is not None:
        meeting_ids = [meeting.id]
    delete_ids = _soft_superseded_mention_ids(meeting_ids=meeting_ids)
    if not delete_ids:
        return 0
    deleted, _ = EntityMention.objects.filter(id__in=delete_ids).delete()
    return deleted


def run_prune_superseded_ner_history(*, meetings=None, dry_run=False) -> dict:
    """
    Materialize NerRunHistory, hard-delete soft-superseded mentions, clean orphans.

    ``meetings`` None = all meetings. Otherwise a Meeting queryset/iterable.
    Returns counts: meetings_touched, history_rows, mentions_deleted, orphans_deleted.
    """
    from apps.meetings.models import Meeting

    if meetings is None:
        meeting_qs = Meeting.objects.all().order_by("id")
        orphan_mode = "all"
        orphan_projects = None
    else:
        if hasattr(meetings, "order_by"):
            meeting_qs = meetings.order_by("id")
        else:
            meeting_qs = Meeting.objects.filter(
                id__in=[getattr(m, "id", m) for m in meetings]
            ).order_by("id")
        orphan_mode = "projects"
        orphan_projects = list(
            {pid for pid in meeting_qs.values_list("project_id", flat=True) if pid}
        )

    history_created = 0
    mentions_deleted = 0
    meetings_touched = 0

    for meeting in meeting_qs.iterator():
        batches = _superseded_ner_run_batches(meeting)
        if not batches:
            continue
        meetings_touched += 1
        if dry_run:
            history_created += len(batches)
            for entry in batches.values():
                mentions_deleted += int(entry.get("mention_count") or 0)
            continue
        history_created += materialize_ner_run_history_for_meeting(meeting)
        mentions_deleted += delete_soft_superseded_mentions(meeting=meeting)

    orphans_deleted = 0
    if not dry_run:
        if orphan_mode == "all":
            orphans_deleted = delete_orphan_dictionary_entities()
        else:
            from apps.projects.models import Project

            for project in Project.objects.filter(id__in=orphan_projects):
                orphans_deleted += delete_orphan_dictionary_entities(project=project)

    return {
        "meetings_touched": meetings_touched,
        "history_rows": history_created,
        "mentions_deleted": mentions_deleted,
        "orphans_deleted": orphans_deleted,
    }


def build_review_hygiene_stats(*, accessible_meetings) -> dict:
    """
    Workspace hygiene aggregates for Review Queue (independent of list filters).

    Scoped to ``accessible_meetings`` plus EntityDictionary rows for those
    projects and global dictionary entries.
    """
    meeting_ids = list(accessible_meetings.values_list("id", flat=True))
    project_ids = list(
        accessible_meetings.values_list("project_id", flat=True).distinct()
    )

    dictionary_qs = EntityDictionary.objects.filter(
        Q(project_id__in=project_ids) | Q(project__isnull=True)
    )
    dictionary_total = dictionary_qs.count()
    dictionary_project = dictionary_qs.filter(project_id__in=project_ids).count()
    dictionary_global = dictionary_qs.filter(project__isnull=True).count()
    dictionary_orphans = (
        dictionary_qs.annotate(
            active_mention_count=Count(
                "mentions",
                filter=~Q(
                    mentions__adjudication_status=EntityMention.AdjudicationStatus.REJECTED
                ),
            )
        )
        .filter(active_mention_count=0)
        .count()
    )

    mention_base = EntityMention.objects.filter(meeting_id__in=meeting_ids)
    mentions_active = exclude_rejected_mentions(mention_base).count()
    mentions_rejected_total = mention_base.filter(
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED
    ).count()
    mentions_soft_superseded = len(
        _soft_superseded_mention_ids(meeting_ids=meeting_ids)
    )
    mentions_rejected = max(0, mentions_rejected_total - mentions_soft_superseded)
    ner_run_history_rows = NerRunHistory.objects.filter(
        meeting_id__in=meeting_ids
    ).count()

    return {
        "dictionary_total": dictionary_total,
        "dictionary_project": dictionary_project,
        "dictionary_global": dictionary_global,
        "dictionary_orphans": dictionary_orphans,
        "mentions_active": mentions_active,
        "mentions_rejected": mentions_rejected,
        "mentions_soft_superseded": mentions_soft_superseded,
        "ner_run_history_rows": ner_run_history_rows,
        "prune_pending": mentions_soft_superseded > 0,
    }


def _coerce_duration_sec(value) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _duration_from_ner_job_metadata(metadata) -> float | None:
    if not isinstance(metadata, dict):
        return None
    duration = _coerce_duration_sec(metadata.get("duration_sec"))
    if duration is not None:
        return duration
    return _coerce_duration_sec(metadata.get("latency_sec"))


def _latest_succeeded_ner_job(meeting):
    from apps.analysis.models import NerRunJob

    cache = getattr(meeting, "_prefetched_objects_cache", None)
    if cache and "ner_run_jobs" in cache:
        for job in meeting.ner_run_jobs.all():
            if job.status == NerRunJob.Status.SUCCEEDED:
                return job
        return None
    return (
        NerRunJob.objects.filter(
            meeting=meeting,
            status=NerRunJob.Status.SUCCEEDED,
        )
        .order_by("-completed_at", "-created_at")
        .first()
    )


def record_ner_run_timing(meeting, *, duration_sec=None, latency_sec=None):
    """Persist the latest successful NER run timing on MeetingAnalysisState.metrics."""
    state = get_or_create_analysis_state(meeting)
    metrics = {**(state.metrics or {})}
    coerced_duration = _coerce_duration_sec(duration_sec)
    coerced_latency = _coerce_duration_sec(latency_sec)
    if coerced_duration is not None:
        metrics["duration_sec"] = coerced_duration
    if coerced_latency is not None:
        metrics["latency_sec"] = coerced_latency
    if metrics == (state.metrics or {}):
        return state
    state.metrics = metrics
    state.save(update_fields=["metrics", "updated_at"])
    return state


def list_ner_run_history(meeting) -> list[dict]:
    """
    Active run (if any) plus compact NerRunHistory rows for the meeting.

    Each item: run_key, status (active|rejected), status_label, run_at,
    run_at_label, mention_count, pipeline_version, duration_sec, duration_label.
    """
    from django.utils.formats import date_format

    from apps.meetings.formatting import format_duration_label

    def _label(value):
        if not value:
            return "Unknown time"
        if timezone.is_naive(value):
            value = timezone.make_aware(value, timezone.get_current_timezone())
        local = timezone.localtime(value)
        return date_format(local, "M j, Y, g:i A")

    def _duration_fields(duration_sec):
        coerced = _coerce_duration_sec(duration_sec)
        return {
            "duration_sec": coerced,
            "duration_label": format_duration_label(coerced) if coerced is not None else "",
        }

    runs = []
    active_qs = exclude_rejected_mentions(EntityMention.objects.filter(meeting=meeting))
    active_count = active_qs.count()
    if active_count:
        state = getattr(meeting, "analysis_state", None)
        run_at = None
        pipeline_version = ""
        duration_sec = None
        if state is not None:
            run_at = (
                state.completed_at
                or state.last_processed_at
                or state.started_at
            )
            pipeline_version = state.pipeline_version or ""
            duration_sec = _coerce_duration_sec((state.metrics or {}).get("duration_sec"))
            if duration_sec is None:
                duration_sec = _coerce_duration_sec((state.metrics or {}).get("latency_sec"))
        if duration_sec is None:
            latest_job = _latest_succeeded_ner_job(meeting)
            if latest_job is not None:
                duration_sec = _duration_from_ner_job_metadata(latest_job.metadata)
        if run_at is None:
            run_at = (
                active_qs.order_by("created_at")
                .values_list("created_at", flat=True)
                .first()
            )
        if not pipeline_version:
            pipeline_version = (
                active_qs.exclude(pipeline_version="")
                .values_list("pipeline_version", flat=True)
                .first()
                or ""
            )
        runs.append(
            {
                "run_key": "active",
                "status": "active",
                "status_label": "active",
                "run_at": run_at,
                "run_at_label": _label(run_at),
                "mention_count": active_count,
                "pipeline_version": pipeline_version,
                **_duration_fields(duration_sec),
            }
        )

    for row in NerRunHistory.objects.filter(meeting=meeting).order_by("-run_at", "-created_at"):
        runs.append(
            {
                "run_key": str(row.id),
                "status": "rejected",
                "status_label": "rejected",
                "run_at": row.run_at,
                "run_at_label": _label(row.run_at),
                "mention_count": row.mention_count,
                "pipeline_version": row.pipeline_version or "",
                **_duration_fields(row.duration_sec),
            }
        )
    return runs


def supersede_active_non_gold_mentions(meeting, *, pipeline_version):
    """
    Make a successful NER import the single active ML run for the meeting.

    Writes a NerRunHistory summary for the prior non-gold active run, then
    hard-deletes those mentions (events CASCADE). Gold and human-rejected
    mentions are preserved. Orphan dictionary rows for the meeting's project
    are cleaned afterward.
    """
    state = getattr(meeting, "analysis_state", None)
    if state is None:
        state = get_or_create_analysis_state(meeting)
    prior_metrics = state.metrics or {}
    prior_duration = _coerce_duration_sec(prior_metrics.get("duration_sec"))
    if prior_duration is None:
        prior_duration = _coerce_duration_sec(prior_metrics.get("latency_sec"))

    old_mentions = EntityMention.objects.filter(
        meeting=meeting,
        is_gold=False,
    ).exclude(adjudication_status=EntityMention.AdjudicationStatus.REJECTED)

    mention_count = old_mentions.count()
    if mention_count == 0:
        return 0

    agg = old_mentions.aggregate(run_at=Min("created_at"))
    run_at = agg["run_at"] or timezone.now()
    prior_pipeline = (
        old_mentions.exclude(pipeline_version="")
        .values_list("pipeline_version", flat=True)
        .first()
        or state.pipeline_version
        or ""
    )
    prior_model = (
        old_mentions.exclude(model_id="")
        .values_list("model_id", flat=True)
        .first()
        or state.model_id
        or ""
    )
    versions = set(old_mentions.values_list("pipeline_version", flat=True))
    reason = (
        "superseded_by_reimport"
        if versions and all((version or "") == pipeline_version for version in versions)
        else "superseded_by_new_pipeline_version"
    )

    NerRunHistory.objects.create(
        meeting=meeting,
        run_at=run_at,
        pipeline_version=prior_pipeline,
        model_id=prior_model,
        mention_count=mention_count,
        duration_sec=prior_duration,
        reason=reason,
    )
    old_mentions.delete()
    delete_orphan_dictionary_entities(project=getattr(meeting, "project", None))
    return mention_count


def start_ner_run(
    meeting,
    *,
    pipeline_version,
    model_id="",
    review_threshold=0.7,
    metadata=None,
):
    """Future-runner entrypoint: mark the meeting as running."""
    return mark_ner_running(
        meeting,
        pipeline_version=pipeline_version,
        model_id=model_id,
        review_threshold=review_threshold,
        metadata=metadata,
    )


def finish_ner_run(meeting, *, success=True, exc_or_code=None, message=None, metadata=None):
    """Future-runner entrypoint: recompute readiness or mark failure."""
    if success:
        return recompute_meeting_ner_status(meeting)
    return mark_ner_failed(
        meeting,
        exc_or_code or "NER_FAILED",
        message=message,
        metadata=metadata,
    )


def recompute_meeting_ner_status(meeting):
    state = get_or_create_analysis_state(meeting)
    now = timezone.now()
    state.ner_status = (
        MeetingAnalysisState.NerStatus.REVIEW
        if active_review_mentions_exist(meeting)
        else MeetingAnalysisState.NerStatus.DONE
    )
    state.last_processed_at = now
    if state.completed_at is None:
        state.completed_at = now
    state.error_code = ""
    state.error_message = ""
    update_fields = [
        "ner_status",
        "completed_at",
        "last_processed_at",
        "error_code",
        "error_message",
        "updated_at",
    ]
    if state.started_at is not None:
        from apps.meetings.formatting import wall_clock_duration_sec

        duration_sec = wall_clock_duration_sec(state.started_at, state.completed_at or now)
        if duration_sec is not None:
            metrics = {**(state.metrics or {})}
            metrics["duration_sec"] = duration_sec
            state.metrics = metrics
            update_fields.append("metrics")
    state.save(update_fields=update_fields)
    return state


def record_gold_import_metadata(meeting, *, gold_version, mentions_imported, metadata=None):
    """Gold import is curated data, not an NER run — status is unchanged."""
    state = get_or_create_analysis_state(meeting)
    now = timezone.now()
    state.metadata = _merge_metadata(
        state,
        metadata,
        last_gold_imported_at=now.isoformat(),
        last_gold_version=gold_version,
        last_gold_mentions_imported=mentions_imported,
    )
    state.save(update_fields=["metadata", "updated_at"])
    return state


def is_meeting_ready_for_review(meeting):
    state = getattr(meeting, "analysis_state", None)
    if state is None:
        state = MeetingAnalysisState.objects.filter(meeting=meeting).first()
    if state is None or state.ner_status != MeetingAnalysisState.NerStatus.REVIEW:
        return False
    return active_review_mentions_exist(meeting)


def is_meeting_ml_export_ready(meeting):
    state = getattr(meeting, "analysis_state", None)
    if state is None:
        state = MeetingAnalysisState.objects.filter(meeting=meeting).first()
    if state is None or state.ner_status not in ML_EXPORT_READY_STATUSES:
        return False
    return active_non_rejected_mentions_exist(meeting)


def is_meeting_ready_for_export(meeting, scope="non_rejected"):
    """
    Scope-aware export readiness.

    ML-oriented scopes require done/review + active mentions.
    Curated scopes (approved/gold_only) are ready when matching rows exist.
    """
    if scope in {"approved", "gold_only"}:
        query = EntityMention.objects.filter(meeting=meeting)
        if scope == "gold_only":
            return query.filter(is_gold=True).exists()
        return query.filter(
            adjudication_status=EntityMention.AdjudicationStatus.APPROVED
        ).exists()
    return is_meeting_ml_export_ready(meeting)


def meeting_has_analytics(meeting):
    if MeetingSummary.objects.filter(meeting=meeting).exists():
        return True
    if EntitySummary.objects.filter(meeting=meeting).exists():
        return True
    return ContradictionCandidate.objects.filter(
        left_summary__meeting=meeting,
    ).exists() or ContradictionCandidate.objects.filter(
        right_summary__meeting=meeting,
    ).exists()


def mark_analytics_stale_if_needed(meeting):
    if not meeting_has_analytics(meeting):
        return None
    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {})}
    metadata["analytics_stale"] = True
    metadata.setdefault("analytics_status", "stale")
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])
    return state


def trigger_analytics_generation(meeting):
    return generate_summaries_for_meeting(meeting)


def generate_summaries_for_meeting(meeting, include_unreviewed=False):
    """
    Legacy deterministic scaffolding for EntitySummary + MeetingSummary.

    Production EntitySummary quality path is the LM Studio pipeline /
    ``EntitySummaryRunJob`` (see ADR-009). Kept for contradictions bootstrap
    when no EntitySummary rows exist, and for unit tests.
    """
    mentions = (
        EntityMention.objects.filter(meeting=meeting)
        .exclude(adjudication_status=EntityMention.AdjudicationStatus.REJECTED)
        .select_related("entity", "meeting_speaker", "speaker_turn")
        .order_by("entity_id", "meeting_speaker_id", "speaker_turn__start_s", "start_s")
    )
    if not include_unreviewed:
        mentions = mentions.filter(needs_human_review=False)

    EntitySummary.objects.filter(meeting=meeting).delete()
    MeetingSummary.objects.filter(meeting=meeting).delete()

    grouped = {}
    for mention in mentions:
        if not mention.entity_id:
            continue
        key = (mention.entity_id, mention.meeting_speaker_id)
        grouped.setdefault(key, []).append(mention)

    summaries = []
    for (entity_id, meeting_speaker_id), items in grouped.items():
        entity = items[0].entity
        speaker_label = "Unknown speaker"
        meeting_speaker = items[0].meeting_speaker
        if meeting_speaker:
            speaker_label = (
                meeting_speaker.speaker.display_name
                if meeting_speaker.speaker_id
                else meeting_speaker.local_label
            ) or speaker_label
        source_refs = [
            {
                "mention_id": str(item.id),
                "turn_id": str(item.speaker_turn_id) if item.speaker_turn_id else None,
                "source_turn_id": item.speaker_turn.source_turn_id if item.speaker_turn_id else "",
                "start_s": item.start_s,
            }
            for item in items
        ]
        mention_texts = ", ".join(dict.fromkeys(item.mention_text for item in items if item.mention_text))
        summaries.append(
            EntitySummary(
                meeting=meeting,
                meeting_speaker_id=meeting_speaker_id,
                entity_id=entity_id,
                summary_text=(
                    f"{speaker_label} mentioned {entity.canonical_name}: {mention_texts}"
                ),
                relation_type="evidence",
                source_refs=source_refs,
            )
        )
    EntitySummary.objects.bulk_create(summaries)

    entity_names = sorted(
        {
            mention.entity.canonical_name
            for mention in mentions
            if mention.entity_id
        }
    )
    meeting_summary = MeetingSummary.objects.create(
        meeting=meeting,
        summary_text=(
            f"Meeting contains {len(summaries)} entity summaries across "
            f"{len(entity_names)} entities."
        ),
        model_name="deterministic-w4-mvp",
        prompt_metadata={"source": "confirmed_mentions", "include_unreviewed": include_unreviewed},
    )

    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {})}
    metadata["analytics_status"] = "summaries_generated"
    metadata["analytics_stale"] = False
    metadata["last_analytics_triggered_at"] = timezone.now().isoformat()
    metadata["entity_summaries_count"] = len(summaries)
    metadata["meeting_summary_id"] = str(meeting_summary.id)
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])
    return {"status": "summaries_generated", "summaries": len(summaries)}


def find_contradictions_for_meeting(meeting):
    summaries = list(
        EntitySummary.objects.filter(meeting=meeting)
        .select_related("entity")
        .order_by("entity_id", "meeting_speaker_id")
    )
    if not summaries:
        generate_summaries_for_meeting(meeting)
        summaries = list(
            EntitySummary.objects.filter(meeting=meeting)
            .select_related("entity")
            .order_by("entity_id", "meeting_speaker_id")
        )

    ContradictionCandidate.objects.filter(left_summary__meeting=meeting).delete()
    created = []
    by_entity = {}
    for summary in summaries:
        by_entity.setdefault(summary.entity_id, []).append(summary)
    for entity_summaries in by_entity.values():
        if len(entity_summaries) < 2:
            continue
        for index, left in enumerate(entity_summaries):
            for right in entity_summaries[index + 1 :]:
                created.append(
                    ContradictionCandidate(
                        entity=left.entity,
                        left_summary=left,
                        right_summary=right,
                        cosine_distance=None,
                        status="candidate",
                        llm_verdict="pending_review",
                    )
                )
    ContradictionCandidate.objects.bulk_create(created)

    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {})}
    metadata["analytics_status"] = "contradictions_found"
    metadata["analytics_stale"] = False
    metadata["last_contradictions_triggered_at"] = timezone.now().isoformat()
    metadata["contradiction_candidates_count"] = len(created)
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])
    return {"status": "contradictions_found", "candidates": len(created)}
