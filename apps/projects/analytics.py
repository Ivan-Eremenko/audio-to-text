"""Project-level entity analytics: scoped queries, filters, and view models."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime
from urllib.parse import urlencode
from uuid import UUID

from django.core.paginator import Paginator
from django.db.models import Count, DateField, Exists, IntegerField, OuterRef, Q, Subquery, TextField, Value
from django.db.models.functions import Cast, Coalesce, Greatest, TruncDate
from django.urls import reverse
from django.utils import timezone
from django.utils.formats import date_format
from django.utils.translation import gettext as _

from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    EntitySummary,
    MeetingAnalysisState,
)
from apps.analysis.services import exclude_rejected_mentions
from apps.core.i18n import CATEGORY_UI_META, RELATION_UI_META, category_chip, relation_chip
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import ProjectMembership

PAGE_SIZE = 20
SORT_LAST_MEETING = "last_meeting"
SORT_MENTIONS = "mentions"
SORT_NAME = "name"
SORT_CHOICES = {SORT_LAST_MEETING, SORT_MENTIONS, SORT_NAME}
HAS_SUMMARY_CHOICES = {"any", "yes", "no"}
STATUS_REVIEW = "review"
STATUS_STALE = "stale"
STATUS_CHOICES = {STATUS_REVIEW, STATUS_STALE}
TAB_ALL = "all"
TAB_REVIEW = "review"
_EPOCH = date(1, 1, 1)


@dataclass
class AnalyticsFilters:
    q: str = ""
    tab: str = TAB_ALL
    categories: tuple[str, ...] = ()
    member_id: str = ""
    meeting_id: str = ""
    date_from: date | None = None
    date_to: date | None = None
    relation: str = ""
    has_summary: str = "any"
    statuses: tuple[str, ...] = ()
    sort: str = SORT_LAST_MEETING
    page: int = 1
    from_meeting_id: str = ""
    project_id: str = ""

    def query_items(self, **overrides) -> list[tuple[str, str]]:
        values = {
            "q": self.q,
            "tab": self.tab,
            "categories": self.categories,
            "member_id": self.member_id,
            "meeting_id": self.meeting_id,
            "date_from": self.date_from,
            "date_to": self.date_to,
            "relation": self.relation,
            "has_summary": self.has_summary,
            "statuses": self.statuses,
            "sort": self.sort,
            "page": self.page,
            "from_meeting_id": self.from_meeting_id,
            "project_id": self.project_id,
        }
        values.update(overrides)
        items: list[tuple[str, str]] = []
        q = str(values.get("q") or "").strip()
        if q:
            items.append(("q", q))
        tab = values.get("tab") or TAB_ALL
        if tab and tab != TAB_ALL:
            items.append(("tab", tab))
        for category in values.get("categories") or ():
            items.append(("category", category))
        project_id = str(values.get("project_id") or "")
        if project_id:
            items.append(("project", project_id))
        member_id = str(values.get("member_id") or "")
        if member_id:
            items.append(("member", member_id))
        meeting_id = str(values.get("meeting_id") or "")
        if meeting_id:
            items.append(("meeting", meeting_id))
        date_from = values.get("date_from")
        if date_from:
            items.append(("date_from", date_from.isoformat()))
        date_to = values.get("date_to")
        if date_to:
            items.append(("date_to", date_to.isoformat()))
        relation = str(values.get("relation") or "")
        if relation:
            items.append(("relation", relation))
        has_summary = values.get("has_summary") or "any"
        if has_summary and has_summary != "any":
            items.append(("has_summary", has_summary))
        for status in values.get("statuses") or ():
            items.append(("status", status))
        sort = values.get("sort") or SORT_LAST_MEETING
        if sort and sort != SORT_LAST_MEETING:
            items.append(("sort", sort))
        page = int(values.get("page") or 1)
        if page > 1:
            items.append(("page", str(page)))
        from_meeting_id = str(values.get("from_meeting_id") or "")
        if from_meeting_id:
            items.append(("from_meeting", from_meeting_id))
        return items

    def querystring(self, **overrides) -> str:
        return urlencode(self.query_items(**overrides))

    def has_active_filters(self, *, implied_project_id: str = "") -> bool:
        if (
            self.q.strip()
            or (self.tab and self.tab != TAB_ALL)
            or self.categories
            or self.member_id
            or self.meeting_id
            or self.date_from
            or self.date_to
            or self.relation
            or (self.has_summary and self.has_summary != "any")
            or self.statuses
            or (self.sort and self.sort != SORT_LAST_MEETING)
        ):
            return True
        return str(self.project_id or "") != str(implied_project_id or "")


@dataclass
class AnalyticsKpis:
    meetings: int = 0
    entities: int = 0
    summaries: int = 0
    identified_speakers: int = 0
    unknown_speakers: int = 0
    review_mentions: int = 0
    stale_meetings: int = 0


@dataclass
class AnalyticsTab:
    key: str
    label: str
    count: int
    is_active: bool
    href: str
    test_id: str
    tooltip: str = ""


@dataclass
class AnalyticsRow:
    meeting_id: UUID
    meeting_title: str
    meeting_date_label: str
    speaker_label: str
    is_unknown_speaker: bool
    relation: dict
    summary_text: str
    has_summary: bool
    mention_count: int
    needs_review: bool
    is_stale: bool
    source_url: str


@dataclass
class AnalyticsMeetingGroup:
    meeting_id: UUID
    title: str
    date_label: str
    mention_count: int
    is_stale: bool
    rows: list[AnalyticsRow]


@dataclass
class AnalyticsEntityCard:
    entity_id: UUID
    name: str
    category: str
    chip: dict
    aliases: list[str]
    description: str
    mention_count: int
    summary_count: int
    meeting_count: int
    needs_review: bool
    is_stale: bool
    groups: list[AnalyticsMeetingGroup]


@dataclass
class AnalyticsPage:
    filters: AnalyticsFilters
    kpis: AnalyticsKpis
    tabs: list[AnalyticsTab]
    entities: list[AnalyticsEntityCard]
    page_obj: object
    page_urls: dict
    member_options: list
    meeting_options: list
    relation_options: list
    project_options: list
    from_meeting: Meeting | None
    results_querystring: str
    empty: bool
    day_counts: dict
    calendar_initial_month: str

    def filters_active(self) -> bool:
        implied_project_id = ""
        if self.from_meeting is not None:
            implied_project_id = str(self.from_meeting.project_id)
        return self.filters.has_active_filters(implied_project_id=implied_project_id)


def parse_uuid(raw) -> str:
    if not raw:
        return ""
    try:
        return str(UUID(str(raw)))
    except (TypeError, ValueError, AttributeError):
        return ""


def parse_date_value(raw) -> date | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _getlist(params, key: str) -> list[str]:
    getter = getattr(params, "getlist", None)
    if callable(getter):
        return [str(value) for value in getter(key) if value]
    value = params.get(key) if hasattr(params, "get") else None
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item]
    return [str(value)] if value else []


def parse_analytics_filters(get) -> AnalyticsFilters:
    valid_categories = set(EntityCategory.values)
    tab = (get.get("tab") or TAB_ALL).strip()
    if tab != TAB_ALL and tab != TAB_REVIEW and tab not in valid_categories:
        tab = TAB_ALL
    relation = (get.get("relation") or "").strip()
    allowed_relations = {item[0] for item in RELATION_UI_META}
    if relation not in allowed_relations:
        relation = ""
    has_summary = (get.get("has_summary") or "any").strip()
    if has_summary not in HAS_SUMMARY_CHOICES:
        has_summary = "any"
    sort = (get.get("sort") or SORT_LAST_MEETING).strip()
    if sort not in SORT_CHOICES:
        sort = SORT_LAST_MEETING
    try:
        page = int(get.get("page") or 1)
    except (TypeError, ValueError):
        page = 1
    if page < 1:
        page = 1
    return AnalyticsFilters(
        q=(get.get("q") or "").strip(),
        tab=tab,
        categories=tuple(
            dict.fromkeys(
                value for value in _getlist(get, "category") if value in valid_categories
            )
        ),
        member_id=parse_uuid(get.get("member")),
        meeting_id=parse_uuid(get.get("meeting")),
        project_id=parse_uuid(get.get("project")),
        date_from=parse_date_value(get.get("date_from")),
        date_to=parse_date_value(get.get("date_to")),
        relation=relation,
        has_summary=has_summary,
        statuses=tuple(
            dict.fromkeys(value for value in _getlist(get, "status") if value in STATUS_CHOICES)
        ),
        sort=sort,
        page=page,
        from_meeting_id=parse_uuid(get.get("from_meeting")),
    )


def meeting_effective_date(meeting) -> date | None:
    if meeting is None:
        return None
    if meeting.meeting_date:
        return meeting.meeting_date
    created = meeting.created_at
    if created is None:
        return None
    if isinstance(created, datetime):
        return created.date()
    return created


def meeting_date_label(meeting) -> str:
    value = meeting_effective_date(meeting)
    if value is None:
        return "—"
    return date_format(value, "M j, Y")


def speaker_label(meeting_speaker) -> str:
    if meeting_speaker is None:
        return _("Unknown speaker")
    membership = getattr(meeting_speaker, "project_membership", None)
    if membership is not None:
        name = (membership.display_name or "").strip()
        if name:
            return name
        user = getattr(membership, "user", None)
        if user is not None and getattr(user, "email", ""):
            return user.email
    speaker = getattr(meeting_speaker, "speaker", None)
    if speaker is not None:
        name = (speaker.display_name or "").strip()
        if name:
            return name
    label = (meeting_speaker.local_label or "").strip()
    return label or _("Unknown speaker")


def is_unknown_speaker(meeting_speaker) -> bool:
    if meeting_speaker is None:
        return True
    return not meeting_speaker.project_membership_id and not meeting_speaker.speaker_id


def alias_list(entity) -> list[str]:
    raw = entity.aliases or []
    if isinstance(raw, str):
        value = raw.strip()
        return [value] if value else []
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    return []


def member_label(membership) -> str:
    name = (membership.display_name or "").strip()
    if name:
        return name
    user = getattr(membership, "user", None)
    return getattr(user, "email", "") or str(membership.id)


def _meeting_day_counts(meetings) -> dict[str, int]:
    rows = (
        meetings.annotate(
            day=Coalesce(
                "meeting_date",
                TruncDate("created_at", tzinfo=timezone.get_current_timezone()),
                output_field=DateField(),
            )
        )
        .values("day")
        .annotate(n=Count("id"))
    )
    return {row["day"].isoformat(): row["n"] for row in rows if row["day"] is not None}


def _calendar_initial_month(filters: AnalyticsFilters) -> str:
    if filters.date_from:
        return filters.date_from.isoformat()[:7]
    return timezone.localdate().isoformat()[:7]


def _date_q(prefix: str, filters: AnalyticsFilters) -> Q:
    query = Q()
    date_field = f"{prefix}meeting_date"
    created_field = f"{prefix}created_at"
    if filters.date_from:
        query &= Q(**{f"{date_field}__gte": filters.date_from}) | (
            Q(**{f"{date_field}__isnull": True})
            & Q(**{f"{created_field}__date__gte": filters.date_from})
        )
    if filters.date_to:
        query &= Q(**{f"{date_field}__lte": filters.date_to}) | (
            Q(**{f"{date_field}__isnull": True})
            & Q(**{f"{created_field}__date__lte": filters.date_to})
        )
    return query


def _scoped_meetings(accessible_meetings, filters: AnalyticsFilters):
    meetings = accessible_meetings
    if filters.meeting_id:
        meetings = meetings.filter(id=filters.meeting_id)
    return meetings.filter(_date_q("", filters))


def _membership_speaker_ids(membership, meetings):
    query = Q(project_membership=membership)
    if membership.speaker_id:
        query |= Q(speaker_id=membership.speaker_id)
    return MeetingSpeaker.objects.filter(meeting__in=meetings).filter(query).values_list(
        "id", flat=True
    )


def _apply_member_filter(mentions, summaries, membership, meetings):
    if membership is None:
        return mentions, summaries
    speaker_ids = _membership_speaker_ids(membership, meetings)
    return (
        mentions.filter(meeting_speaker_id__in=speaker_ids),
        summaries.filter(meeting_speaker_id__in=speaker_ids),
    )


def _stale_meeting_ids(meetings) -> set:
    stale = set()
    for state in MeetingAnalysisState.objects.filter(meeting__in=meetings).only(
        "meeting_id", "metadata"
    ):
        if (state.metadata or {}).get("analytics_stale") is True:
            stale.add(state.meeting_id)
    return stale


def _search_entity_ids(q: str, mentions, summaries, entities):
    if not q:
        return None
    mention_match = mentions.filter(
        Q(meeting__title__icontains=q)
        | Q(meeting_speaker__local_label__icontains=q)
        | Q(meeting_speaker__speaker__display_name__icontains=q)
        | Q(meeting_speaker__project_membership__display_name__icontains=q)
        | Q(meeting_speaker__project_membership__user__email__icontains=q)
    )
    summary_match = summaries.filter(
        Q(summary_text__icontains=q)
        | Q(meeting__title__icontains=q)
        | Q(meeting_speaker__local_label__icontains=q)
        | Q(meeting_speaker__speaker__display_name__icontains=q)
        | Q(meeting_speaker__project_membership__display_name__icontains=q)
        | Q(meeting_speaker__project_membership__user__email__icontains=q)
    )
    return (
        entities.annotate(
            _alias_text=Coalesce(
                Cast("aliases", TextField()),
                Value("", output_field=TextField()),
                output_field=TextField(),
            )
        )
        .filter(
            Q(canonical_name__icontains=q)
            | Q(description__icontains=q)
            | Q(_alias_text__icontains=q)
            | Exists(mention_match.filter(entity_id=OuterRef("pk")))
            | Exists(summary_match.filter(entity_id=OuterRef("pk")))
        )
        .values("id")
    )


def build_source_url(
    *,
    meeting,
    entity,
    meeting_speaker,
    source_refs,
    mentions_by_id,
    turns_by_id,
) -> str:
    """Build a meeting-detail deep link from the first valid source ref on this meeting."""
    mention_id = None
    turn_id = None
    for ref in source_refs or []:
        if not isinstance(ref, dict):
            continue
        raw_mention = parse_uuid(ref.get("mention_id"))
        raw_turn = parse_uuid(ref.get("turn_id"))
        mention = mentions_by_id.get(UUID(raw_mention)) if raw_mention else None
        if mention is not None and mention.meeting_id != meeting.id:
            mention = None
        turn = turns_by_id.get(UUID(raw_turn)) if raw_turn else None
        if turn is not None and turn.meeting_id != meeting.id:
            turn = None
        if mention is None and turn is None:
            continue
        if mention is not None:
            mention_id = mention.id
            turn_id = mention.speaker_turn_id or (turn.id if turn is not None else None)
        else:
            turn_id = turn.id
        break

    params = []
    if mention_id:
        params.append(("mention", str(mention_id)))
    if entity is not None:
        params.append(("entity", str(entity.id)))
    if meeting_speaker is not None:
        params.append(("speaker", str(meeting_speaker.id)))
    url = reverse("meetings:detail", args=[meeting.id])
    if params:
        url = f"{url}?{urlencode(params)}"
    if turn_id:
        url = f"{url}#turn-{turn_id}"
    return url


def _mention_source_url(mention, entity) -> str:
    params = [("mention", str(mention.id)), ("entity", str(entity.id))]
    if mention.meeting_speaker_id:
        params.append(("speaker", str(mention.meeting_speaker_id)))
    url = f"{reverse('meetings:detail', args=[mention.meeting_id])}?{urlencode(params)}"
    if mention.speaker_turn_id:
        url = f"{url}#turn-{mention.speaker_turn_id}"
    return url


def _ordered_entities(entities, filters: AnalyticsFilters, meeting_ids):
    last_mention = Subquery(
        exclude_rejected_mentions(
            EntityMention.objects.filter(
                entity_id=OuterRef("pk"),
                meeting_id__in=meeting_ids,
            )
        )
        .annotate(d=Coalesce("meeting__meeting_date", TruncDate("meeting__created_at")))
        .order_by("-d")
        .values("d")[:1],
        output_field=DateField(),
    )
    last_summary = Subquery(
        EntitySummary.objects.filter(
            entity_id=OuterRef("pk"),
            meeting_id__in=meeting_ids,
        )
        .annotate(d=Coalesce("meeting__meeting_date", TruncDate("meeting__created_at")))
        .order_by("-d")
        .values("d")[:1],
        output_field=DateField(),
    )
    mention_count = Subquery(
        exclude_rejected_mentions(
            EntityMention.objects.filter(
                entity_id=OuterRef("pk"),
                meeting_id__in=meeting_ids,
            )
        )
        .order_by()
        .values("entity_id")
        .annotate(c=Count("id"))
        .values("c"),
        output_field=IntegerField(),
    )
    epoch = Value(_EPOCH, output_field=DateField())
    annotated = entities.annotate(
        mention_count=Coalesce(mention_count, Value(0)),
        last_activity=Greatest(
            Coalesce(last_mention, epoch),
            Coalesce(last_summary, epoch),
        ),
    )
    if filters.sort == SORT_NAME:
        return annotated.order_by("canonical_name", "id")
    if filters.sort == SORT_MENTIONS:
        return annotated.order_by("-mention_count", "canonical_name", "id")
    return annotated.order_by("-last_activity", "canonical_name", "id")


def _hydrate_cards(entities, mentions, summaries, stale_ids, filters: AnalyticsFilters):
    entity_ids = [entity.id for entity in entities]
    if not entity_ids:
        return []

    mention_rows = list(
        mentions.filter(entity_id__in=entity_ids).select_related(
            "meeting",
            "meeting_speaker",
            "meeting_speaker__speaker",
            "meeting_speaker__project_membership",
            "meeting_speaker__project_membership__user",
            "speaker_turn",
            "entity",
        )
    )
    summary_rows = list(
        summaries.filter(entity_id__in=entity_ids).select_related(
            "meeting",
            "meeting_speaker",
            "meeting_speaker__speaker",
            "meeting_speaker__project_membership",
            "meeting_speaker__project_membership__user",
            "entity",
        )
    )

    ref_mention_ids = []
    ref_turn_ids = []
    for summary in summary_rows:
        for ref in summary.source_refs or []:
            if not isinstance(ref, dict):
                continue
            mention_id = parse_uuid(ref.get("mention_id"))
            turn_id = parse_uuid(ref.get("turn_id"))
            if mention_id:
                ref_mention_ids.append(mention_id)
            if turn_id:
                ref_turn_ids.append(turn_id)
    mentions_by_id = {
        mention.id: mention
        for mention in EntityMention.objects.filter(id__in=ref_mention_ids).select_related(
            "speaker_turn"
        )
    }
    turns_by_id = {turn.id: turn for turn in SpeakerTurn.objects.filter(id__in=ref_turn_ids)}

    mention_groups: dict[tuple, dict] = defaultdict(
        lambda: {"count": 0, "needs_review": False, "first": None}
    )
    for mention in mention_rows:
        key = (mention.entity_id, mention.meeting_id, mention.meeting_speaker_id)
        group = mention_groups[key]
        group["count"] += 1
        if mention.needs_human_review:
            group["needs_review"] = True
        if group["first"] is None:
            group["first"] = mention

    summary_keys: dict[tuple, EntitySummary] = {}
    for summary in summary_rows:
        if filters.relation and summary.relation_type != filters.relation:
            continue
        key = (summary.entity_id, summary.meeting_id, summary.meeting_speaker_id)
        summary_keys[key] = summary

    cards = []
    for entity in entities:
        groups_map: dict[UUID, list[AnalyticsRow]] = defaultdict(list)
        meeting_meta: dict[UUID, Meeting] = {}
        keys = set()
        for key in summary_keys:
            if key[0] == entity.id:
                keys.add(key)
        if not filters.relation and filters.has_summary != "yes":
            for key in mention_groups:
                if key[0] == entity.id:
                    keys.add(key)
        if filters.has_summary == "no":
            keys = {key for key in keys if key not in summary_keys}

        for key in keys:
            summary = summary_keys.get(key)
            mention_info = mention_groups.get(key) or {
                "count": 0,
                "needs_review": False,
                "first": None,
            }
            if summary is not None:
                meeting = summary.meeting
                meeting_speaker = summary.meeting_speaker
                source_url = build_source_url(
                    meeting=meeting,
                    entity=entity,
                    meeting_speaker=meeting_speaker,
                    source_refs=summary.source_refs,
                    mentions_by_id=mentions_by_id,
                    turns_by_id=turns_by_id,
                )
                summary_text = summary.summary_text
                has_summary = True
                relation = relation_chip(summary.relation_type)
            else:
                first_mention = mention_info["first"]
                if first_mention is None:
                    continue
                meeting = first_mention.meeting
                meeting_speaker = first_mention.meeting_speaker
                source_url = _mention_source_url(first_mention, entity)
                summary_text = ""
                has_summary = False
                relation = relation_chip("")

            meeting_meta[meeting.id] = meeting
            groups_map[meeting.id].append(
                AnalyticsRow(
                    meeting_id=meeting.id,
                    meeting_title=meeting.title,
                    meeting_date_label=meeting_date_label(meeting),
                    speaker_label=speaker_label(meeting_speaker),
                    is_unknown_speaker=is_unknown_speaker(meeting_speaker),
                    relation=relation,
                    summary_text=summary_text,
                    has_summary=has_summary,
                    mention_count=mention_info["count"],
                    needs_review=mention_info["needs_review"],
                    is_stale=meeting.id in stale_ids,
                    source_url=source_url,
                )
            )

        meeting_groups = []
        for meeting in sorted(
            meeting_meta.values(),
            key=lambda item: (
                meeting_effective_date(item) or _EPOCH,
                item.created_at or datetime.min,
                item.title,
            ),
            reverse=True,
        ):
            rows = sorted(
                groups_map[meeting.id],
                key=lambda row: (row.is_unknown_speaker, row.speaker_label.casefold()),
            )
            meeting_groups.append(
                AnalyticsMeetingGroup(
                    meeting_id=meeting.id,
                    title=meeting.title,
                    date_label=meeting_date_label(meeting),
                    mention_count=sum(row.mention_count for row in rows),
                    is_stale=meeting.id in stale_ids,
                    rows=rows,
                )
            )

        mention_count = sum(
            info["count"] for key, info in mention_groups.items() if key[0] == entity.id
        )
        summary_count = sum(1 for key in summary_keys if key[0] == entity.id)
        needs_review = any(
            info["needs_review"] for key, info in mention_groups.items() if key[0] == entity.id
        )
        is_stale = any(group.is_stale for group in meeting_groups)
        cards.append(
            AnalyticsEntityCard(
                entity_id=entity.id,
                name=entity.canonical_name,
                category=entity.category,
                chip=category_chip(entity.category),
                aliases=alias_list(entity),
                description=(entity.description or "").strip(),
                mention_count=mention_count,
                summary_count=summary_count,
                meeting_count=len(meeting_groups),
                needs_review=needs_review,
                is_stale=is_stale,
                groups=meeting_groups,
            )
        )
    return cards


def _dictionary_scope_q(project, accessible_meetings) -> Q:
    if project is not None:
        return Q(project=project) | Q(project__isnull=True)
    return Q(project_id__in=accessible_meetings.values("project_id")) | Q(project__isnull=True)


def _tab_href(filters: AnalyticsFilters, tab: str) -> str:
    qs = filters.querystring(tab=tab, page=1)
    path = reverse("projects:analytics_index")
    return f"{path}?{qs}" if qs else path


def _speaker_kpis(mentions, summaries) -> tuple[int, int]:
    identified_ids = set()
    unknown_count = 0
    speaker_rows = MeetingSpeaker.objects.filter(
        Q(id__in=mentions.values("meeting_speaker_id"))
        | Q(id__in=summaries.values("meeting_speaker_id"))
    ).exclude(id__isnull=True)
    for speaker in speaker_rows.only("id", "project_membership_id", "speaker_id"):
        if speaker.project_membership_id:
            identified_ids.add(f"m:{speaker.project_membership_id}")
        elif speaker.speaker_id:
            identified_ids.add(f"s:{speaker.speaker_id}")
        else:
            unknown_count += 1
    return len(identified_ids), unknown_count


def _scope_kpis(project, accessible_meetings) -> AnalyticsKpis:
    mentions = exclude_rejected_mentions(
        EntityMention.objects.filter(meeting__in=accessible_meetings, entity_id__isnull=False)
    )
    summaries = EntitySummary.objects.filter(meeting__in=accessible_meetings)
    identified, unknown = _speaker_kpis(mentions, summaries)
    entities = EntityDictionary.objects.filter(
        _dictionary_scope_q(project, accessible_meetings)
    ).filter(Q(id__in=mentions.values("entity_id")) | Q(id__in=summaries.values("entity_id")))
    return AnalyticsKpis(
        meetings=accessible_meetings.count(),
        entities=entities.count(),
        summaries=summaries.count(),
        identified_speakers=identified,
        unknown_speakers=unknown,
        review_mentions=mentions.filter(needs_human_review=True).count(),
        stale_meetings=len(_stale_meeting_ids(accessible_meetings)),
    )


def build_project_analytics(*, project, accessible_meetings, get, project_options=None) -> AnalyticsPage:
    filters = parse_analytics_filters(get)
    if project is not None:
        filters.project_id = str(project.id)
        accessible_meetings = accessible_meetings.filter(project=project)
    else:
        filters.project_id = ""

    from_meeting = None
    if filters.from_meeting_id:
        from_meeting = accessible_meetings.filter(id=filters.from_meeting_id).first()
        if from_meeting is None:
            filters.from_meeting_id = ""
    if filters.meeting_id and not accessible_meetings.filter(id=filters.meeting_id).exists():
        filters.meeting_id = ""

    scoped_meetings = _scoped_meetings(accessible_meetings, filters)
    membership = None
    if filters.member_id:
        membership_qs = ProjectMembership.objects.filter(id=filters.member_id)
        if project is not None:
            membership_qs = membership_qs.filter(project=project)
        else:
            membership_qs = membership_qs.filter(
                project_id__in=accessible_meetings.values("project_id")
            )
        membership = membership_qs.select_related("user", "speaker").first()
        if membership is None:
            filters.member_id = ""

    mentions = exclude_rejected_mentions(
        EntityMention.objects.filter(meeting__in=scoped_meetings, entity_id__isnull=False)
    )
    summaries = EntitySummary.objects.filter(meeting__in=scoped_meetings)
    mentions, summaries = _apply_member_filter(mentions, summaries, membership, scoped_meetings)

    entities = EntityDictionary.objects.filter(
        _dictionary_scope_q(project, accessible_meetings)
    ).filter(Q(id__in=mentions.values("entity_id")) | Q(id__in=summaries.values("entity_id")))

    search_ids = _search_entity_ids(filters.q, mentions, summaries, entities)
    if search_ids is not None:
        entities = entities.filter(id__in=search_ids)
    if filters.categories:
        entities = entities.filter(category__in=filters.categories)
    if filters.relation:
        entities = entities.filter(
            id__in=summaries.filter(relation_type=filters.relation).values("entity_id")
        )

    has_summary_ids = summaries.values("entity_id")
    if filters.has_summary == "yes":
        entities = entities.filter(id__in=has_summary_ids)
    elif filters.has_summary == "no":
        entities = entities.exclude(id__in=has_summary_ids)

    stale_ids = _stale_meeting_ids(scoped_meetings)
    review_entity_ids = mentions.filter(needs_human_review=True).values("entity_id")
    stale_entity_ids = EntityDictionary.objects.filter(
        Q(id__in=mentions.filter(meeting_id__in=stale_ids).values("entity_id"))
        | Q(id__in=summaries.filter(meeting_id__in=stale_ids).values("entity_id"))
    ).values("id")

    if filters.statuses:
        status_query = Q()
        if STATUS_REVIEW in filters.statuses:
            status_query |= Q(id__in=review_entity_ids)
        if STATUS_STALE in filters.statuses:
            status_query |= Q(id__in=stale_entity_ids)
        entities = entities.filter(status_query)

    pre_tab_entities = entities
    tab_counts = {
        TAB_ALL: pre_tab_entities.count(),
        TAB_REVIEW: pre_tab_entities.filter(
            Q(id__in=review_entity_ids) | Q(id__in=stale_entity_ids)
        ).count(),
    }
    for value, _label in EntityCategory.choices:
        tab_counts[value] = pre_tab_entities.filter(category=value).count()

    if filters.tab == TAB_REVIEW:
        entities = pre_tab_entities.filter(
            Q(id__in=review_entity_ids) | Q(id__in=stale_entity_ids)
        )
    elif filters.tab in EntityCategory.values:
        entities = pre_tab_entities.filter(category=filters.tab)
    else:
        entities = pre_tab_entities

    meeting_ids = list(scoped_meetings.values_list("id", flat=True))
    ordered = _ordered_entities(entities, filters, meeting_ids)
    paginator = Paginator(ordered, PAGE_SIZE)
    page_obj = paginator.get_page(filters.page)
    page_entities = list(page_obj.object_list)

    displayed_summaries = summaries
    if filters.relation:
        displayed_summaries = displayed_summaries.filter(relation_type=filters.relation)
    cards = _hydrate_cards(page_entities, mentions, displayed_summaries, stale_ids, filters)

    tabs = [
        AnalyticsTab(
            key=TAB_ALL,
            label=_("All"),
            count=tab_counts[TAB_ALL],
            is_active=filters.tab == TAB_ALL,
            href=_tab_href(filters, TAB_ALL),
            test_id="pa-tab-all",
        )
    ]
    for value, label in EntityCategory.choices:
        meta = CATEGORY_UI_META.get(value, {})
        tabs.append(
            AnalyticsTab(
                key=value,
                label=meta.get("code") or str(label),
                count=tab_counts.get(value, 0),
                is_active=filters.tab == value,
                href=_tab_href(filters, value),
                test_id=f"pa-tab-{meta.get('code', value)}",
                tooltip=str(label),
            )
        )
    tabs.append(
        AnalyticsTab(
            key=TAB_REVIEW,
            label=_("Review"),
            count=tab_counts[TAB_REVIEW],
            is_active=filters.tab == TAB_REVIEW,
            href=_tab_href(filters, TAB_REVIEW),
            test_id="pa-tab-review",
            tooltip=_(
                "Entities with mentions that need review or summaries from stale meetings"
            ),
        )
    )

    memberships = ProjectMembership.objects.filter(
        project_id__in=accessible_meetings.values("project_id")
    ).select_related("user", "speaker")
    if project is not None:
        memberships = memberships.filter(project=project)
    member_options = [
        {"id": membership.id, "label": member_label(membership)}
        for membership in memberships.order_by("display_name", "user__email")
    ]
    meeting_options = list(accessible_meetings.order_by("-meeting_date", "-created_at", "title"))
    relation_options = [
        {"key": key, "code": code, "label": _(label)}
        for key, code, label, _tooltip in RELATION_UI_META
    ]

    page_urls = {"previous": "", "next": "", "numbers": []}
    if page_obj.has_previous():
        page_urls["previous"] = filters.querystring(page=page_obj.previous_page_number())
    if page_obj.has_next():
        page_urls["next"] = filters.querystring(page=page_obj.next_page_number())
    page_urls["numbers"] = [
        (number, filters.querystring(page=number))
        for number in page_obj.paginator.page_range
        if abs(number - page_obj.number) < 3 or number in {1, page_obj.paginator.num_pages}
    ]

    return AnalyticsPage(
        filters=filters,
        kpis=_scope_kpis(project, accessible_meetings),
        tabs=tabs,
        entities=cards,
        page_obj=page_obj,
        page_urls=page_urls,
        member_options=member_options,
        meeting_options=meeting_options,
        relation_options=relation_options,
        project_options=list(project_options or []),
        from_meeting=from_meeting,
        results_querystring=filters.querystring(),
        empty=not cards,
        day_counts=_meeting_day_counts(accessible_meetings),
        calendar_initial_month=_calendar_initial_month(filters),
    )
