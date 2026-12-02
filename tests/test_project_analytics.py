"""Project entity analytics: permissions, scope, filters, pagination, HTMX, deep links."""

from __future__ import annotations

from datetime import date
from uuid import uuid4

import pytest
from django.contrib.auth import get_user_model
from django.http import QueryDict
from django.urls import reverse

from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    EntitySummary,
    MeetingAnalysisState,
)
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.analytics import (
    PAGE_SIZE,
    AnalyticsFilters,
    build_source_url,
    parse_analytics_filters,
)
from apps.projects.models import Project, ProjectMembership, ProjectMemberRole


User = get_user_model()


def _user(email: str, **kwargs):
    return User.objects.create_user(email=email, password="password", **kwargs)


def _member(project, user, **kwargs):
    defaults = {"is_project_manager": True, "display_name": user.email}
    defaults.update(kwargs)
    membership, _ = ProjectMembership.objects.get_or_create(
        project=project, user=user, defaults=defaults
    )
    return membership


def _meeting(project, title, *, sample_id=None, meeting_date=None, organizer=None):
    return Meeting.objects.create(
        project=project,
        title=title,
        sample_id=sample_id or title.lower().replace(" ", "_"),
        meeting_date=meeting_date,
        organizer_membership=organizer,
    )


def _speaker(meeting, label, *, membership=None, speaker=None, identified=False):
    return MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label=label,
        project_membership=membership,
        speaker=speaker,
        is_identified=identified,
    )


def _turn(meeting, meeting_speaker, source_id, text="hello"):
    return SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_turn_id=source_id,
        start_s=0.0,
        end_s=1.0,
        text=text,
    )


def _entity(project, name, category=EntityCategory.SYSTEM, **kwargs):
    return EntityDictionary.objects.create(
        project=project,
        canonical_name=name,
        category=category,
        **kwargs,
    )


def _mention(meeting, meeting_speaker, turn, entity, text, **kwargs):
    payload = {
        "meeting": meeting,
        "meeting_speaker": meeting_speaker,
        "speaker_turn": turn,
        "entity": entity,
        "mention_text": text,
        "normalized_text": entity.canonical_name,
        "category": entity.category,
        "context_evidence": text,
    }
    payload.update(kwargs)
    return EntityMention.objects.create(**payload)


def _summary(meeting, meeting_speaker, entity, text, *, relation="current_state", source_refs=None):
    return EntitySummary.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        entity=entity,
        summary_text=text,
        relation_type=relation,
        source_refs=source_refs or [],
    )


def _stale(meeting):
    state, _ = MeetingAnalysisState.objects.get_or_create(meeting=meeting)
    metadata = dict(state.metadata or {})
    metadata["analytics_stale"] = True
    state.metadata = metadata
    state.save(update_fields=["metadata"])
    return state


def _login(client, user):
    client.force_login(user)
    return user


@pytest.fixture
def analytics_world():
    project = Project.objects.create(name="Analytics Project")
    other_project = Project.objects.create(name="Other Analytics Project")
    pm = _user("analytics-pm@example.test")
    viewer = _user("analytics-viewer@example.test")
    outsider = _user("analytics-outsider@example.test")
    pm_membership = _member(project, pm, is_project_manager=True, display_name="Analytics PM")
    viewer_role = ProjectMemberRole.objects.get(project=project, code="viewer")
    viewer_membership = _member(
        project,
        viewer,
        is_project_manager=False,
        display_name="Analytics Viewer",
        role=viewer_role,
    )
    _member(other_project, outsider, is_project_manager=True, display_name="Other Owner")

    linked_speaker = Speaker.objects.create(project=project, display_name="Linked Person")
    pm_membership.speaker = linked_speaker
    pm_membership.save(update_fields=["speaker"])

    meeting_a = _meeting(
        project, "Alpha Standup", meeting_date=date(2024, 1, 10), organizer=pm_membership
    )
    meeting_b = _meeting(
        project, "Beta Planning", meeting_date=date(2024, 2, 20), organizer=pm_membership
    )
    other_meeting = _meeting(other_project, "Other Company Sync", meeting_date=date(2024, 3, 1))

    spk_a_member = _speaker(
        meeting_a, "Speaker_1", membership=viewer_membership, identified=True
    )
    spk_a_linked = _speaker(
        meeting_a, "Speaker_PM", membership=pm_membership, speaker=linked_speaker, identified=True
    )
    spk_a_unknown = _speaker(meeting_a, "Speaker_1_unknown")
    spk_b_unknown = _speaker(meeting_b, "Speaker_1")
    spk_other = _speaker(other_meeting, "Speaker_X")

    turn_a = _turn(meeting_a, spk_a_member, "turn_a", "CRM billing review")
    turn_a2 = _turn(meeting_a, spk_a_unknown, "turn_a2", "local unknown")
    turn_b = _turn(meeting_b, spk_b_unknown, "turn_b", "proposal for CRM")
    turn_other = _turn(other_meeting, spk_other, "turn_other", "secret")

    project_entity = _entity(
        project,
        "Billing CRM",
        EntityCategory.SYSTEM,
        aliases=["CRM"],
        description="Customer billing system",
    )
    process_entity = _entity(project, "Onboarding", EntityCategory.BUSINESS_PROCESS)
    mention_only = _entity(project, "Quiet Metric", EntityCategory.METRIC)
    global_entity = _entity(None, "Global Role", EntityCategory.ROLE, aliases=["glob-role"])
    inactive_global = _entity(None, "Idle Global", EntityCategory.DOCUMENT)
    other_entity = _entity(other_project, "Secret Doc", EntityCategory.DOCUMENT)
    rejected_only = _entity(project, "Rejected Only", EntityCategory.CONSTRAINT)
    summary_only = _entity(project, "Summary Only", EntityCategory.DECISION)

    mention_review = _mention(
        meeting_a,
        spk_a_member,
        turn_a,
        project_entity,
        "CRM",
        needs_human_review=True,
    )
    _mention(meeting_a, spk_a_linked, turn_a, process_entity, "onboarding")
    _mention(meeting_a, spk_a_unknown, turn_a2, mention_only, "quiet metric")
    _mention(meeting_b, spk_b_unknown, turn_b, project_entity, "billing CRM")
    _mention(meeting_a, spk_a_member, turn_a, global_entity, "global role")
    _mention(meeting_other := other_meeting, spk_other, turn_other, other_entity, "secret doc")
    _mention(
        meeting_a,
        spk_a_member,
        turn_a,
        rejected_only,
        "rejected",
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )
    _mention(meeting_other, spk_other, turn_other, inactive_global, "idle")

    _summary(
        meeting_a,
        spk_a_member,
        project_entity,
        "Viewer described CRM current state",
        source_refs=[
            {
                "mention_id": str(mention_review.id),
                "turn_id": str(turn_a.id),
                "source_turn_id": "turn_a",
                "start_s": 0.0,
            }
        ],
    )
    _summary(
        meeting_b,
        spk_b_unknown,
        project_entity,
        "Unknown speaker proposed CRM change",
        relation="proposal",
        source_refs=[{"mention_id": str(uuid4()), "turn_id": str(uuid4())}],
    )
    _summary(
        meeting_a,
        spk_a_linked,
        process_entity,
        "PM summarized onboarding",
        source_refs=[{"turn_id": str(turn_a.id)}],
    )
    _summary(meeting_a, spk_a_member, global_entity, "Global role is used here")
    _summary(
        meeting_a,
        spk_a_member,
        summary_only,
        "Decision without mentions",
        relation="decision",
    )
    _stale(meeting_b)

    return {
        "project": project,
        "other_project": other_project,
        "pm": pm,
        "viewer": viewer,
        "outsider": outsider,
        "pm_membership": pm_membership,
        "viewer_membership": viewer_membership,
        "meeting_a": meeting_a,
        "meeting_b": meeting_b,
        "other_meeting": other_meeting,
        "spk_a_member": spk_a_member,
        "spk_a_linked": spk_a_linked,
        "spk_a_unknown": spk_a_unknown,
        "spk_b_unknown": spk_b_unknown,
        "turn_a": turn_a,
        "mention_review": mention_review,
        "project_entity": project_entity,
        "process_entity": process_entity,
        "mention_only": mention_only,
        "global_entity": global_entity,
        "inactive_global": inactive_global,
        "other_entity": other_entity,
        "rejected_only": rejected_only,
        "summary_only": summary_only,
    }


@pytest.mark.django_db
def test_parse_analytics_filters_normalizes_invalid_values():
    filters = parse_analytics_filters(
        QueryDict("tab=nope&status=x&member=bad&page=-3&has_summary=maybe&sort=no&meeting=zzz&project=zzz")
    )
    assert filters.tab == "all"
    assert filters.statuses == ()
    assert filters.member_id == ""
    assert filters.meeting_id == ""
    assert filters.project_id == ""
    assert filters.page == 1
    assert filters.has_summary == "any"
    assert filters.sort == "last_meeting"


def test_analytics_filters_has_active_filters():
    project_id = str(uuid4())
    assert AnalyticsFilters().has_active_filters() is False
    assert AnalyticsFilters(page=2).has_active_filters() is False
    assert AnalyticsFilters(from_meeting_id=str(uuid4())).has_active_filters() is False
    assert AnalyticsFilters(q="CRM").has_active_filters() is True
    assert AnalyticsFilters(project_id=project_id).has_active_filters() is True
    assert AnalyticsFilters(project_id=project_id).has_active_filters(
        implied_project_id=project_id
    ) is False
    assert AnalyticsFilters(project_id=project_id, q="CRM").has_active_filters(
        implied_project_id=project_id
    ) is True
    assert AnalyticsFilters().has_active_filters(implied_project_id=project_id) is True
    assert AnalyticsFilters(statuses=("review",)).has_active_filters() is True
    assert AnalyticsFilters(sort="name").has_active_filters() is True


def _clear_filters_attrs(html: str) -> str:
    before, after = html.split('data-testid="pa-clear-filters"', 1)
    return before.rsplit("<a", 1)[-1] + after.split(">", 1)[0]


@pytest.mark.django_db
def test_analytics_requires_login_and_hides_foreign_scope(client, analytics_world):
    url = reverse("projects:analytics", args=[analytics_world["project"].id])
    assert client.get(url).status_code == 302

    _login(client, analytics_world["outsider"])
    assert client.get(url).status_code == 403

    _login(client, analytics_world["viewer"])
    html = client.get(url).content.decode()
    assert "Billing CRM" in html
    assert "Global Role" in html
    assert "Quiet Metric" in html
    assert "Summary Only" in html
    assert "Onboarding" in html
    assert "Rejected Only" not in html
    assert "Idle Global" not in html
    assert "Secret Doc" not in html
    assert "Beta Planning" not in html
    assert "Other Company Sync" not in html
    assert "Speaker_1_unknown" in html
    assert html.count("Speaker_1") >= 1


@pytest.mark.django_db
def test_analytics_pm_sees_project_meetings_and_does_not_merge_local_labels(
    client, analytics_world
):
    _login(client, analytics_world["pm"])
    html = client.get(
        reverse("projects:analytics", args=[analytics_world["project"].id])
    ).content.decode()
    assert "Alpha Standup" in html
    assert "Beta Planning" in html
    assert "Speaker_1_unknown" in html
    assert html.count("Speaker_1") >= 2
    assert "Secret Doc" not in html
    assert "Idle Global" not in html


@pytest.mark.django_db
def test_analytics_kpis_and_tab_counts(client, analytics_world):
    _login(client, analytics_world["pm"])
    html = client.get(
        reverse("projects:analytics", args=[analytics_world["project"].id])
    ).content.decode()
    assert 'data-testid="pa-kpis"' in html
    assert ">2<" in html
    assert "Billing CRM" in html
    assert 'data-testid="pa-tab-all"' in html
    assert 'data-testid="pa-tab-review"' in html


@pytest.mark.django_db
def test_analytics_filters_search_relation_summary_status_member_and_dates(
    client, analytics_world
):
    _login(client, analytics_world["pm"])
    url = reverse("projects:analytics", args=[analytics_world["project"].id])

    search = client.get(url, {"q": "CRM"}).content.decode()
    assert "Billing CRM" in search
    assert "Quiet Metric" not in search

    alias = client.get(url, {"q": "glob-role"}).content.decode()
    assert "Global Role" in alias

    summary_search = client.get(url, {"q": "proposed CRM change"}).content.decode()
    assert "Billing CRM" in summary_search

    meeting_search = client.get(url, {"q": "Beta Planning"}).content.decode()
    assert "Billing CRM" in meeting_search
    assert "Quiet Metric" not in meeting_search

    speaker_search = client.get(url, {"q": "Analytics Viewer"}).content.decode()
    assert "Billing CRM" in speaker_search

    relation = client.get(url, {"relation": "proposal"}).content.decode()
    assert "Billing CRM" in relation
    assert "Onboarding" not in relation

    has_yes = client.get(url, {"has_summary": "yes"}).content.decode()
    assert "Billing CRM" in has_yes
    assert "Quiet Metric" not in has_yes

    has_no = client.get(url, {"has_summary": "no"}).content.decode()
    assert "Quiet Metric" in has_no
    assert "Summary not available" in has_no
    assert "Billing CRM" not in has_no

    review = client.get(url, {"status": "review"}).content.decode()
    assert "Billing CRM" in review

    stale = client.get(url, {"status": "stale"}).content.decode()
    assert "Billing CRM" in stale

    member = client.get(
        url, {"member": str(analytics_world["viewer_membership"].id)}
    ).content.decode()
    assert "Billing CRM" in member
    assert "Quiet Metric" not in member

    meeting = client.get(
        url, {"meeting": str(analytics_world["meeting_b"].id)}
    ).content.decode()
    assert "Billing CRM" in meeting
    assert "Quiet Metric" not in meeting
    results = meeting.split('data-testid="pa-results"', 1)[-1]
    assert "Alpha Standup" not in results

    dated = client.get(url, {"date_from": "2024-02-01", "date_to": "2024-02-28"}).content.decode()
    assert "Billing CRM" in dated
    assert "Quiet Metric" not in dated
    dated_filters = dated.split('data-testid="pa-filters"', 1)[1].split('id="pa-dynamic"', 1)[0]
    dated_label = dated_filters.split("data-date-filter-label", 1)[1].split("</span>", 1)[0]
    assert "Feb 1" in dated_label
    assert "Feb 28, 2024" in dated_label
    assert "Any date" not in dated_label
    assert 'data-date-filter-clear' in dated_filters

    tab = client.get(url, {"tab": EntityCategory.METRIC}).content.decode()
    assert "Quiet Metric" in tab
    assert "Billing CRM" not in tab

    review_tab = client.get(url, {"tab": "review"}).content.decode()
    assert "Billing CRM" in review_tab


@pytest.mark.django_db
def test_analytics_date_filter_uses_range_picker(client, analytics_world):
    _login(client, analytics_world["pm"])
    html = client.get(
        reverse("projects:analytics", args=[analytics_world["project"].id])
    ).content.decode()
    filters = html.split('data-testid="pa-filters"', 1)[1].split('id="pa-dynamic"', 1)[0]
    assert 'data-testid="pa-date-filter"' in filters
    assert 'data-date-filter-apply="form"' in filters
    assert "Any date" in filters
    assert "Select start, then end" in filters
    assert "Filter by date range" in filters
    assert 'id="pa-date-from"' not in html
    assert 'id="pa-date-to"' not in html
    assert 'type="date"' not in filters
    assert 'id="pa-day-counts"' in html
    assert '"2024-01-10"' in html
    assert '"2024-02-20"' in html
    assert '"2024-03-01"' not in html.split('id="pa-day-counts"', 1)[1].split("</script>", 1)[0]


@pytest.mark.django_db
def test_analytics_sort_and_unknown_speakers_are_not_member_options(
    client, analytics_world
):
    _login(client, analytics_world["pm"])
    url = reverse("projects:analytics", args=[analytics_world["project"].id])
    html = client.get(url, {"sort": "name"}).content.decode()
    names = ["Billing CRM", "Global Role", "Onboarding", "Quiet Metric", "Summary Only"]
    positions = [html.find(name) for name in names]
    assert all(pos >= 0 for pos in positions)
    assert positions == sorted(positions)
    assert "Speaker_1_unknown" not in html.split('id="pa-member"', 1)[1].split("</select>", 1)[0]


@pytest.mark.django_db
def test_analytics_pagination_preserves_query_and_htmx_partial(
    client, analytics_world, monkeypatch
):
    monkeypatch.setattr("apps.projects.analytics.PAGE_SIZE", 2)
    _login(client, analytics_world["pm"])
    url = reverse("projects:analytics", args=[analytics_world["project"].id])
    first = client.get(url, {"sort": "name", "q": ""})
    html = first.content.decode()
    assert "main-fixed" in html
    assert "pa-body" in html
    assert "pa-page-hdr" in html
    assert 'data-testid="pa-pager"' in html
    assert 'data-testid="pa-groups-toggle"' in html
    assert "Collapse all" in html
    assert "page=2" in html
    assert "sort=name" in html

    second = client.get(url, {"sort": "name", "page": "2"})
    assert second.status_code == 200
    assert 'data-testid="pa-card"' in second.content.decode()

    partial = client.get(
        url, {"sort": "name"}, HTTP_HX_REQUEST="true"
    ).content.decode()
    assert 'data-testid="pa-results"' in partial
    assert 'data-testid="pa-page"' not in partial
    assert "<h1" not in partial

    restored = client.get(
        url,
        {"sort": "name"},
        HTTP_HX_REQUEST="true",
        HTTP_HX_HISTORY_RESTORE_REQUEST="true",
    ).content.decode()
    assert 'data-testid="pa-results"' in restored
    assert 'data-testid="pa-page"' in restored
    assert "<h1" in restored


@pytest.mark.django_db
def test_analytics_empty_state_and_entry_points(client, analytics_world):
    empty_project = Project.objects.create(name="Empty Analytics")
    user = analytics_world["pm"]
    _member(empty_project, user, is_project_manager=True, display_name=user.email)
    _login(client, user)
    empty_html = client.get(
        reverse("projects:analytics", args=[empty_project.id])
    ).content.decode()
    assert 'data-testid="pa-empty"' in empty_html
    assert "No entities match the current filters." in empty_html
    assert 'data-testid="pa-groups-toggle"' not in empty_html

    team = client.get(
        reverse("projects:team", args=[analytics_world["project"].id])
    ).content.decode()
    assert 'data-testid="pa-link-from-team"' in team
    meeting = client.get(
        reverse("meetings:detail", args=[analytics_world["meeting_a"].id])
    ).content.decode()
    assert 'data-testid="pa-link-from-meeting"' in meeting
    assert f'data-entity-id="{analytics_world["project_entity"].id}"' in meeting
    assert f'project={analytics_world["project"].id}' in meeting.replace("&amp;", "&")
    assert f'from_meeting={analytics_world["meeting_a"].id}' in meeting.replace("&amp;", "&")

    analytics = client.get(
        reverse("projects:analytics", args=[analytics_world["project"].id]),
        {"from_meeting": str(analytics_world["meeting_a"].id)},
    ).content.decode()
    assert 'data-testid="pa-link-meeting"' in analytics
    assert 'data-testid="pa-link-team"' in analytics
    filters = analytics.split('data-testid="pa-project"', 1)[1].split("</select>", 1)[0]
    assert f'value="{analytics_world["project"].id}"' in filters
    assert "selected" in filters.split(f'value="{analytics_world["project"].id}"', 1)[1].split(">", 1)[0]


@pytest.mark.django_db
def test_analytics_index_sidebar_and_project_filter(client, analytics_world):
    _login(client, analytics_world["pm"])
    meetings = client.get(reverse("meetings:list")).content.decode()
    index_url = reverse("projects:analytics_index")
    assert 'data-testid="pa-nav-analytics"' in meetings
    assert index_url in meetings

    html = client.get(index_url).content.decode()
    assert 'data-testid="pa-project"' in html
    assert "data-full-page-filter" in html.split('id="pa-project"', 1)[1].split(">", 1)[0]
    assert "from:select:not([name=project])" in html
    assert 'data-testid="pa-search-clear"' in html
    assert 'data-search-clear' in html
    empty_clear = html.split('data-testid="pa-search-clear"', 1)[1].split(">", 1)[0]
    assert "hidden" in empty_clear
    filters_html = html.split('id="pa-filters"', 1)[1].split("</form>", 1)[0]
    assert "Apply filters" not in filters_html
    assert ">Apply<" in filters_html.replace(" ", "")
    assert 'data-testid="pa-clear-filters"' in filters_html
    assert "hidden" in _clear_filters_attrs(filters_html)
    assert f'href="{index_url}"' in _clear_filters_attrs(filters_html)

    searched = client.get(index_url, {"q": "CRM"}).content.decode()
    assert 'class="search-in has-clear"' in searched
    searched_clear = searched.split('data-testid="pa-search-clear"', 1)[1].split(">", 1)[0]
    assert "hidden" not in searched_clear
    assert 'aria-label="Clear search"' in searched
    searched_clear_filters = _clear_filters_attrs(searched)
    assert "hidden" not in searched_clear_filters
    assert f'href="{index_url}"' in searched_clear_filters
    assert "All projects" in html
    assert "Analytics Project" in html.split('data-testid="pa-project"', 1)[1].split("</select>", 1)[0]
    assert "Other Analytics Project" not in html.split('data-testid="pa-project"', 1)[1].split("</select>", 1)[0]
    assert "Billing CRM" in html
    assert "Secret Doc" not in html
    assert 'data-testid="pa-link-team"' not in html

    from_meeting = client.get(
        index_url, {"from_meeting": str(analytics_world["meeting_a"].id)}
    ).content.decode()
    project_select = from_meeting.split('data-testid="pa-project"', 1)[1].split("</select>", 1)[0]
    assert f'value="{analytics_world["project"].id}"' in project_select
    selected = project_select.split(f'value="{analytics_world["project"].id}"', 1)[1].split(">", 1)[0]
    assert "selected" in selected
    assert "All projects" not in from_meeting.split('class="page-sub"', 1)[1].split("</p>", 1)[0]
    assert "Analytics Project" in from_meeting.split('class="page-sub"', 1)[1].split("</p>", 1)[0]
    assert 'data-testid="pa-link-team"' in from_meeting
    assert "Beta Planning" in from_meeting.split('id="pa-meeting"', 1)[1].split("</select>", 1)[0]
    assert "Other Company Sync" not in from_meeting.split('id="pa-meeting"', 1)[1].split("</select>", 1)[0]
    from_meeting_clear = _clear_filters_attrs(from_meeting)
    assert "hidden" in from_meeting_clear
    assert f"from_meeting={analytics_world['meeting_a'].id}" in from_meeting_clear.replace("&amp;", "&")

    from_meeting_q = client.get(
        index_url,
        {"from_meeting": str(analytics_world["meeting_a"].id), "q": "CRM"},
    ).content.decode()
    from_meeting_q_clear = _clear_filters_attrs(from_meeting_q)
    assert "hidden" not in from_meeting_q_clear
    assert f"from_meeting={analytics_world['meeting_a'].id}" in from_meeting_q_clear.replace("&amp;", "&")
    assert "q=" not in from_meeting_q_clear

    _member(analytics_world["other_project"], analytics_world["pm"], display_name="PM Other")
    both = client.get(index_url).content.decode()
    assert "Billing CRM" in both
    assert "Secret Doc" in both
    options = both.split('data-testid="pa-project"', 1)[1].split("</select>", 1)[0]
    assert "Analytics Project" in options
    assert "Other Analytics Project" in options

    filtered = client.get(
        index_url, {"project": str(analytics_world["project"].id)}
    ).content.decode()
    assert "Billing CRM" in filtered
    assert "Secret Doc" not in filtered
    assert "Other Company Sync" not in filtered.split('id="pa-meeting"', 1)[1].split("</select>", 1)[0]
    selected = filtered.split('data-testid="pa-project"', 1)[1].split("</select>", 1)[0]
    assert "selected" in selected.split(f'value="{analytics_world["project"].id}"', 1)[1].split(">", 1)[0]
    assert "hidden" not in _clear_filters_attrs(filtered)
    assert f'href="{index_url}"' in _clear_filters_attrs(filtered)

    cleared = client.get(
        index_url,
        {
            "project": "",
            "from_meeting": str(analytics_world["meeting_a"].id),
        },
    ).content.decode()
    assert "Billing CRM" in cleared
    assert "Secret Doc" in cleared
    all_option = cleared.split('data-testid="pa-project"', 1)[1].split("</option>", 1)[0]
    assert "selected" in all_option

    invalid = client.get(index_url, {"project": str(uuid4())}).content.decode()
    assert "Billing CRM" in invalid
    assert "Secret Doc" in invalid

    _login(client, analytics_world["outsider"])
    outsider = client.get(index_url).content.decode()
    assert "Secret Doc" in outsider
    assert "Billing CRM" not in outsider
    outsider_options = outsider.split('data-testid="pa-project"', 1)[1].split("</select>", 1)[0]
    assert f'value="{analytics_world["project"].id}"' not in outsider_options
    assert f'value="{analytics_world["other_project"].id}"' in outsider_options


@pytest.mark.django_db
def test_analytics_deep_links_full_partial_and_fallback(client, analytics_world):
    _login(client, analytics_world["pm"])
    html = client.get(
        reverse("projects:analytics", args=[analytics_world["project"].id])
    ).content.decode()
    mention = analytics_world["mention_review"]
    turn = analytics_world["turn_a"]
    entity = analytics_world["project_entity"]
    speaker = analytics_world["spk_a_member"]
    full = (
        f"/meetings/{analytics_world['meeting_a'].id}/"
        f"?mention={mention.id}&entity={entity.id}&speaker={speaker.id}#turn-{turn.id}"
    )
    assert full in html.replace("&amp;", "&")
    assert 'data-testid="pa-open-source"' in html

    fallback = build_source_url(
        meeting=analytics_world["meeting_b"],
        entity=entity,
        meeting_speaker=analytics_world["spk_b_unknown"],
        source_refs=[{"mention_id": str(uuid4())}],
        mentions_by_id={},
        turns_by_id={},
    )
    assert str(analytics_world["meeting_b"].id) in fallback
    assert "mention=" not in fallback
    assert f"entity={entity.id}" in fallback
    assert f"speaker={analytics_world['spk_b_unknown'].id}" in fallback
    assert "#turn-" not in fallback

    partial = build_source_url(
        meeting=analytics_world["meeting_a"],
        entity=analytics_world["process_entity"],
        meeting_speaker=analytics_world["spk_a_linked"],
        source_refs=[{"turn_id": str(turn.id)}],
        mentions_by_id={},
        turns_by_id={turn.id: turn},
    )
    assert f"entity={analytics_world['process_entity'].id}" in partial
    assert f"#turn-{turn.id}" in partial
    assert "mention=" not in partial

    detail = client.get(
        reverse("meetings:detail", args=[analytics_world["meeting_a"].id]),
        {"entity": str(entity.id), "speaker": str(speaker.id)},
    )
    assert detail.status_code == 200
    body = detail.content.decode()
    assert f'data-entity-id="{entity.id}"' in body


@pytest.mark.django_db
def test_analytics_i18n_chrome_is_independent_of_user_content(client, analytics_world):
    _login(client, analytics_world["pm"])
    url = reverse("projects:analytics", args=[analytics_world["project"].id])
    en = client.get(url).content.decode()
    assert "Entity analytics" in en
    assert "Billing CRM" in en
    assert "Any date" in en
    assert "Open source" in en
    assert "Collapse all" in en
    assert 'data-testid="pa-stale-help"' in en
    assert "Mentions or entity links changed after these summaries were generated" in en

    client.post(reverse("set_language"), {"language": "ru", "next": url})
    ru = client.get(url).content.decode()
    assert "Аналитика сущностей" in ru
    assert "Billing CRM" in ru
    assert "Любая дата" in ru
    assert "Any date" not in ru
    assert "Открыть источник" in ru
    assert "Свернуть все" in ru
    assert "Развернуть все" in ru
    assert "Collapse all" not in ru
    assert "Сводка недоступна" in ru or "Summary not available" not in ru
    assert "Нужна проверка" in ru or "Needs review" not in ru
    assert "Упоминания или связи сущностей менялись после генерации этих сводок" in ru
    assert "Mentions or entity links changed after these summaries were generated" not in ru


@pytest.mark.django_db
def test_collapsed_meeting_group_shows_total_mention_count(client, analytics_world):
    meeting = analytics_world["meeting_a"]
    speaker = analytics_world["spk_a_member"]
    other_speaker = analytics_world["spk_a_unknown"]
    entity = analytics_world["project_entity"]
    extra_turn = _turn(meeting, other_speaker, "turn_crm_extra", "another CRM")
    _mention(meeting, speaker, analytics_world["turn_a"], entity, "CRM again")
    _mention(meeting, other_speaker, extra_turn, entity, "another CRM")

    _login(client, analytics_world["pm"])
    html = client.get(
        reverse("projects:analytics", args=[analytics_world["project"].id])
    ).content.decode()
    card = html.split(f'data-entity-id="{entity.id}"', 1)[1]
    card = card.split('data-testid="pa-card"', 1)[0]
    start = card.index('pa-group-title">Alpha Standup</span>')
    summary = card[start : card.index("</summary>", start)]
    assert 'data-testid="pa-group-mentions">3×</span>' in summary


@pytest.mark.django_db
def test_analytics_groups_toggle_chrome_is_in_tabs(client, analytics_world):
    _login(client, analytics_world["pm"])
    html = client.get(
        reverse("projects:analytics", args=[analytics_world["project"].id])
    ).content.decode()
    tabs = html.split('class="pa-tabs"', 1)[1]
    tabs = tabs.split('id="pa-results"', 1)[0]
    results = html.split('data-testid="pa-results"', 1)[1]
    assert 'data-testid="pa-groups-toggle"' in tabs
    assert 'data-label-collapse="Collapse all"' in tabs
    assert 'data-label-expand="Expand all"' in tabs
    assert 'data-testid="pa-groups-toggle"' not in results
    assert 'class="pa-group"' in results
    assert "open" in results.split('class="pa-group"', 1)[1].split(">", 1)[0]
