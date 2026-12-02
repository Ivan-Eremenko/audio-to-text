"""Smoke tests for the Django Templates + HTMX review UI."""

from __future__ import annotations

import pytest
from django.urls import reverse
from django.contrib.auth import get_user_model

from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
    EntityMentionEvent,
    EntitySummary,
    MeetingAnalysisState,
    MeetingSummary,
)
from apps.diarization.models import SpeakerTurn, SpeakerTurnSegment, TranscriptSegment
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project, ProjectMembership


def _meeting() -> Meeting:
    project = Project.objects.create(name="Web Test Project")
    user = get_user_model().objects.order_by("created_at").first()
    if user:
        ProjectMembership.objects.get_or_create(
            project=project,
            user=user,
            defaults={"is_project_manager": True, "display_name": user.email},
        )
    return Meeting.objects.create(
        project=project,
        title="Web Test Meeting",
        sample_id="web_test_meeting",
    )


def _mention(needs_review: bool = True) -> EntityMention:
    meeting = _meeting()
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="turn_web_test_meeting_0000",
        start_s=0.0,
        end_s=5.0,
        text="Нужно обновить отчет по закупкам",
    )
    entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="Отчет по закупкам",
        category=EntityCategory.DOCUMENT,
    )
    return EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=entity,
        mention_text="отчет по закупкам",
        normalized_text="Отчет по закупкам",
        category=EntityCategory.DOCUMENT,
        pipeline_version="test-v1",
        confidence=0.5,
        needs_human_review=needs_review,
        context_evidence="Нужно обновить отчет",
    )


@pytest.mark.django_db
def test_meeting_pages_render(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=mention.meeting,
        local_label="Speaker_1",
    )
    mention.meeting_speaker = meeting_speaker
    mention.speaker_turn.meeting_speaker = meeting_speaker
    mention.speaker_turn.save(update_fields=["meeting_speaker"])
    mention.save(update_fields=["meeting_speaker"])

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    assert b"Web Test Meeting" in list_response.content
    list_html = list_response.content.decode()
    assert "main-fixed" in list_html
    assert "meetings-list-layout" in list_html
    assert "meetings-list-body" in list_html
    assert "Context Status" in list_html
    assert 'data-testid="meeting-context-list-status"' in list_html
    assert 'data-meeting-context-status="missing"' in list_html

    detail_response = client.get(reverse("meetings:detail", args=[mention.meeting.id]))
    assert detail_response.status_code == 200
    content = detail_response.content.decode()
    assert "turn_web_test_meeting_0000" in content
    assert 'data-filter="document"' in content
    assert 'data-entity-key="document:' in content
    assert "speaker-quotes-trigger" in content
    assert f"/meetings/{mention.meeting.id}/speakers/{meeting_speaker.id}/quotes/" in content
    assert 'data-meeting-speaker-ids="' in content
    assert f'data-meeting-speaker-id="{meeting_speaker.id}"' in content
    assert "data-speaker-counts=" in content
    assert 'class="spk-tabs"' in content
    assert f'data-speaker-filter="{meeting_speaker.id}"' in content
    assert "Speaker_1" in content
    assert 'class="transcript-body"' in content
    assert 'data-entity-search' in content
    assert 'data-entity-search-clear' in content
    assert 'placeholder="Search entities…"' in content
    assert 'data-transcript-search' in content
    assert 'data-transcript-search-clear' in content
    assert 'placeholder="Search transcript…"' in content


@pytest.mark.django_db
def test_meetings_list_counts_avoid_cartesian_join(client) -> None:
    """List aggregates must not JOIN speakers×turns×mentions in one COUNT query."""
    from django.test.utils import CaptureQueriesContext
    from django.db import connection

    user = get_user_model().objects.create_user(
        email="listcounts@example.com", password="password"
    )
    client.force_login(user)
    project = Project.objects.create(name="List Counts Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    meeting = Meeting.objects.create(
        project=project, title="Dense Meeting", sample_id="dense_m"
    )
    speakers = [
        MeetingSpeaker.objects.create(
            meeting=meeting,
            local_label=f"S{i}",
            is_identified=(i == 0),
        )
        for i in range(3)
    ]
    for i in range(40):
        SpeakerTurn.objects.create(
            meeting=meeting,
            meeting_speaker=speakers[i % 3],
            source_turn_id=f"turn_dense_{i:04d}",
            start_s=float(i),
            end_s=float(i) + 1.0,
            text=f"turn text {i}",
        )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Dense Doc",
        category=EntityCategory.DOCUMENT,
    )
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    for i in range(25):
        EntityMention.objects.create(
            meeting=meeting,
            speaker_turn=turn,
            meeting_speaker=speakers[0],
            entity=entity,
            mention_text=f"doc {i}",
            normalized_text="Dense Doc",
            category=EntityCategory.DOCUMENT,
            pipeline_version="test-v1",
            confidence=0.9,
            needs_human_review=(i < 2),
            adjudication_status=(
                EntityMention.AdjudicationStatus.REJECTED
                if i == 24
                else EntityMention.AdjudicationStatus.DRAFT
            ),
            context_evidence="ctx",
        )

    with CaptureQueriesContext(connection) as ctx:
        response = client.get(reverse("meetings:list"))

    assert response.status_code == 200
    body = response.content.decode()
    assert "Dense Meeting" in body
    assert "24" in body and "entities" in body
    assert "1/3" in body

    heavy = [
        q["sql"]
        for q in ctx.captured_queries
        if "COUNT(" in q["sql"].upper()
        and "speaker_turns" in q["sql"]
        and "entity_mentions" in q["sql"]
        and "meeting_speakers" in q["sql"]
    ]
    assert heavy == []


@pytest.mark.django_db
def test_meetings_list_filters_by_project(client) -> None:
    user = get_user_model().objects.create_user(email="projfilter@example.com", password="password")
    client.force_login(user)
    project_a = Project.objects.create(name="Alpha Meetings")
    project_b = Project.objects.create(name="Beta Meetings")
    ProjectMembership.objects.create(
        project=project_a, user=user, is_project_manager=True, display_name=user.email
    )
    ProjectMembership.objects.create(
        project=project_b, user=user, is_project_manager=True, display_name=user.email
    )
    Meeting.objects.create(project=project_a, title="Alpha Kickoff", sample_id="alpha_m")
    Meeting.objects.create(project=project_b, title="Beta Sync", sample_id="beta_m")

    page = client.get(reverse("meetings:list"))
    body = page.content.decode()
    assert page.status_code == 200
    assert "Alpha Kickoff" in body
    assert "Beta Sync" in body
    assert 'aria-label="Filter Project"' in body
    assert 'data-col-filter-toggle' in body
    assert 'name="project"' in body
    assert "Alpha Meetings" in body
    assert "Beta Meetings" in body
    assert 'form="meeting-project-filter"' in body

    filtered = client.get(
        reverse("meetings:list"),
        {"project": [str(project_a.id)]},
    )
    filtered_body = filtered.content.decode()
    assert filtered.status_code == 200
    assert "Alpha Kickoff" in filtered_body
    assert "Beta Sync" not in filtered_body
    assert 'class="col-filter-clear"' in filtered_body
    assert 'aria-label="Clear Project filter"' in filtered_body
    assert ">Clear<" in filtered_body
    assert "filtered" in filtered_body


@pytest.mark.django_db
def test_meetings_list_sorts_by_date(client) -> None:
    from datetime import timedelta

    from django.utils import timezone

    user = get_user_model().objects.create_user(email="datesort@example.com", password="password")
    client.force_login(user)
    project = Project.objects.create(name="Date Sort Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    older = Meeting.objects.create(project=project, title="Older Meeting", sample_id="older_m")
    newer = Meeting.objects.create(project=project, title="Newer Meeting", sample_id="newer_m")
    now = timezone.now()
    Meeting.objects.filter(pk=older.pk).update(created_at=now - timedelta(days=2))
    Meeting.objects.filter(pk=newer.pk).update(created_at=now - timedelta(days=1))

    default_page = client.get(reverse("meetings:list"))
    default_body = default_page.content.decode()
    assert default_page.status_code == 200
    assert 'class="th-sort"' in default_body
    assert "Date ↓" in default_body
    assert default_body.index("Newer Meeting") < default_body.index("Older Meeting")

    asc = client.get(reverse("meetings:list"), {"sort": "created_at"})
    asc_body = asc.content.decode()
    assert asc.status_code == 200
    assert "Date ↑" in asc_body
    assert 'class="sorted"' in asc_body
    assert asc_body.index("Older Meeting") < asc_body.index("Newer Meeting")

    desc = client.get(reverse("meetings:list"), {"sort": "-created_at"})
    desc_body = desc.content.decode()
    assert "Date ↓" in desc_body
    assert desc_body.index("Newer Meeting") < desc_body.index("Older Meeting")


@pytest.mark.django_db
def test_meetings_list_filters_by_date(client) -> None:
    from datetime import timedelta

    from django.utils import timezone

    user = get_user_model().objects.create_user(email="datefilter@example.com", password="password")
    client.force_login(user)
    project = Project.objects.create(name="Date Filter Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    day_a = Meeting.objects.create(project=project, title="Monday Sync", sample_id="day_a")
    day_b = Meeting.objects.create(project=project, title="Tuesday Sync", sample_id="day_b")
    same_day = Meeting.objects.create(project=project, title="Monday Follow-up", sample_id="day_a2")
    day_c = Meeting.objects.create(project=project, title="Wednesday Sync", sample_id="day_c")
    base = timezone.now().replace(hour=12, minute=0, second=0, microsecond=0)
    Meeting.objects.filter(pk=day_a.pk).update(created_at=base - timedelta(days=3))
    Meeting.objects.filter(pk=same_day.pk).update(
        created_at=base - timedelta(days=3) + timedelta(hours=3)
    )
    Meeting.objects.filter(pk=day_b.pk).update(created_at=base - timedelta(days=2))
    Meeting.objects.filter(pk=day_c.pk).update(created_at=base - timedelta(days=1))

    target = timezone.localtime(base - timedelta(days=3)).date().isoformat()
    mid = timezone.localtime(base - timedelta(days=2)).date().isoformat()
    other = timezone.localtime(base - timedelta(days=1)).date().isoformat()

    page = client.get(reverse("meetings:list"))
    body = page.content.decode()
    assert page.status_code == 200
    assert 'data-date-filter' in body
    assert 'id="meeting-day-counts"' in body
    assert f'"{target}": 2' in body or f'"{target}":2' in body
    assert f'"{mid}": 1' in body or f'"{mid}":1' in body
    assert "Any date" in body
    assert "Select start, then end" in body
    assert "Sort: Newest" not in body

    single = client.get(
        reverse("meetings:list"),
        {"date_from": target, "date_to": target},
    )
    single_body = single.content.decode()
    assert single.status_code == 200
    assert "Monday Sync" in single_body
    assert "Monday Follow-up" in single_body
    assert "Tuesday Sync" not in single_body
    assert "Wednesday Sync" not in single_body
    assert 'class="date-filter-clear"' in single_body

    ranged = client.get(
        reverse("meetings:list"),
        {"date_from": target, "date_to": mid},
    )
    ranged_body = ranged.content.decode()
    assert ranged.status_code == 200
    assert "Monday Sync" in ranged_body
    assert "Tuesday Sync" in ranged_body
    assert "Wednesday Sync" not in ranged_body
    assert " – " in ranged_body

    legacy = client.get(reverse("meetings:list"), {"date": target})
    legacy_body = legacy.content.decode()
    assert legacy.status_code == 200
    assert "Monday Sync" in legacy_body
    assert "Tuesday Sync" not in legacy_body

    cleared = client.get(reverse("meetings:list"), {"date_from": "not-a-date"})
    cleared_body = cleared.content.decode()
    assert cleared.status_code == 200
    assert "Monday Sync" in cleared_body
    assert "Wednesday Sync" in cleared_body


@pytest.mark.django_db
def test_entity_quotes_partial_render(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    entity_key = f"document:{mention.entity.canonical_name.casefold()}"

    response = client.get(
        reverse("meetings:entity_quotes", args=[mention.meeting.id]),
        {"entity_key": entity_key},
        HTTP_HX_REQUEST="true",
    )

    assert response.status_code == 200
    content = response.content.decode()
    assert "Quotes" in content
    assert "Отчет по закупкам" in content
    assert "Нужно обновить" in content or "отчет по закупкам" in content
    assert f"turn-{mention.speaker_turn_id}" in content
    assert "spk-ava" in content
    assert "eqp-hit" in content or "eqp-text" in content


@pytest.mark.django_db
def test_duplicate_mentions_are_deduped_in_panel_and_quotes(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    EntityMention.objects.create(
        meeting=mention.meeting,
        speaker_turn=mention.speaker_turn,
        entity=mention.entity,
        mention_text=mention.mention_text,
        normalized_text=mention.normalized_text,
        category=mention.category,
        pipeline_version="test-v1-dup",
        confidence=0.5,
        needs_human_review=False,
        start_s=mention.start_s,
        end_s=mention.end_s,
    )
    entity_key = f"document:{mention.entity.canonical_name.casefold()}"

    detail_response = client.get(reverse("meetings:detail", args=[mention.meeting.id]))
    assert detail_response.status_code == 200
    content = detail_response.content.decode()
    assert content.count('class="entity-item"') == 1
    assert ">1×<" in content

    quotes_response = client.get(
        reverse("meetings:entity_quotes", args=[mention.meeting.id]),
        {"entity_key": entity_key},
        HTTP_HX_REQUEST="true",
    )
    assert quotes_response.status_code == 200
    quotes_content = quotes_response.content.decode()
    assert "1 occurrence" in quotes_content
    assert quotes_content.count('class="eqp-quote') == 1


@pytest.mark.django_db
def test_entity_quotes_exclude_rejected_mentions(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    active = _mention(needs_review=False)
    turn_old = SpeakerTurn.objects.create(
        meeting=active.meeting,
        source_turn_id="turn_rejected_quote_0000",
        start_s=20.0,
        end_s=25.0,
        text="Старое вхождение отчета по закупкам в прошлом прогоне.",
    )
    EntityMention.objects.create(
        meeting=active.meeting,
        speaker_turn=turn_old,
        entity=active.entity,
        mention_text="отчет по закупкам",
        normalized_text=active.normalized_text,
        category=active.category,
        pipeline_version="test-v0-superseded",
        confidence=0.3,
        needs_human_review=False,
        start_s=20.0,
        end_s=21.0,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )
    entity_key = f"document:{active.entity.canonical_name.casefold()}"

    detail = client.get(reverse("meetings:detail", args=[active.meeting.id]))
    detail_body = detail.content.decode()
    assert f'data-entity-key="{entity_key}"' in detail_body
    assert 'data-full-count="1"' in detail_body

    quotes = client.get(
        reverse("meetings:entity_quotes", args=[active.meeting.id]),
        {"entity_key": entity_key},
        HTTP_HX_REQUEST="true",
    )
    assert quotes.status_code == 200
    quotes_body = quotes.content.decode()
    assert "1 occurrence" in quotes_body
    assert "2 occurrence" not in quotes_body
    assert quotes_body.count('class="eqp-quote') == 1
    assert f"turn-{active.speaker_turn_id}" in quotes_body
    assert f"turn-{turn_old.id}" not in quotes_body


@pytest.mark.django_db
def test_linked_unlinked_duplicate_prefers_dictionary_key_for_quotes(client) -> None:
    """Same span can exist as raw NER + linked dictionary rows with different labels."""
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="turn_transpose_0000",
        start_s=10.0,
        end_s=15.0,
        text="Нам нужно таблицу транспонировать.",
    )
    entity = EntityDictionary.objects.create(
        project=meeting.project,
        canonical_name="таблица транспонировать",
        category=EntityCategory.BUSINESS_PROCESS,
    )
    # Unlinked surface form first in DB order — previously won arbitrary dedupe.
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=None,
        mention_text="таблицу транспонировать",
        normalized_text="таблицу транспонировать",
        category=EntityCategory.BUSINESS_PROCESS,
        pipeline_version="test-v1-raw",
        confidence=0.4,
        needs_human_review=False,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=entity,
        mention_text="таблицу транспонировать",
        normalized_text="таблица транспонировать",
        category=EntityCategory.BUSINESS_PROCESS,
        pipeline_version="test-v1-linked",
        confidence=0.9,
        needs_human_review=False,
    )
    entity_key = "business_process:таблица транспонировать"

    detail_response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert detail_response.status_code == 200
    content = detail_response.content.decode()
    assert content.count('class="entity-item"') == 1
    assert f'data-entity-key="{entity_key}"' in content
    assert ">1×<" in content

    quotes_response = client.get(
        reverse("meetings:entity_quotes", args=[meeting.id]),
        {"entity_key": entity_key},
        HTTP_HX_REQUEST="true",
    )
    assert quotes_response.status_code == 200
    quotes_content = quotes_response.content.decode()
    assert "таблица транспонировать" in quotes_content
    assert "No transcript quotes found" not in quotes_content
    assert quotes_content.count('class="eqp-quote') == 1
    assert "транспонировать" in quotes_content


@pytest.mark.django_db
def test_review_queue_and_entity_dictionary_render(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    _mention()

    review_response = client.get(reverse("analysis:review_queue"))
    assert review_response.status_code == 200
    review_html = review_response.content.decode()
    assert "отчет по закупкам" in review_html
    assert 'value="merged"' not in review_html
    assert ">Merged<" not in review_html

    entities_response = client.get(reverse("analysis:entity_dictionary"))
    assert entities_response.status_code == 200
    entities_content = entities_response.content.decode()
    assert "Отчет по закупкам" in entities_content
    assert 'id="entity-meetings-panel"' in entities_content
    assert "entity-dict-row" in entities_content
    assert "/analysis/entities/" in entities_content
    assert "/meetings/" in entities_content
    assert "nav-badge" in review_html


@pytest.mark.django_db
def test_entity_meetings_panel_links_to_first_occurrence(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    project = Project.objects.create(name="Meetings Panel Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Марка / Бренд",
        category=EntityCategory.PRODUCT_GROUP,
    )
    meeting_a = Meeting.objects.create(
        project=project,
        title="Kickoff",
        sample_id="meetings_panel_a",
    )
    meeting_b = Meeting.objects.create(
        project=project,
        title="Follow-up",
        sample_id="meetings_panel_b",
    )
    meeting_empty = Meeting.objects.create(
        project=project,
        title="No Mentions Yet",
        sample_id="meetings_panel_c",
    )
    turn_late = SpeakerTurn.objects.create(
        meeting=meeting_a,
        source_turn_id="turn_a_late",
        start_s=40.0,
        end_s=45.0,
        text="Позже снова про марку",
    )
    turn_first = SpeakerTurn.objects.create(
        meeting=meeting_a,
        source_turn_id="turn_a_first",
        start_s=10.0,
        end_s=15.0,
        text="Говорим про марку",
    )
    turn_b = SpeakerTurn.objects.create(
        meeting=meeting_b,
        source_turn_id="turn_b_first",
        start_s=5.0,
        end_s=8.0,
        text="Бренд в follow-up",
    )
    first_a = EntityMention.objects.create(
        meeting=meeting_a,
        speaker_turn=turn_first,
        entity=entity,
        mention_text="марку",
        normalized_text="Марка / Бренд",
        category=EntityCategory.PRODUCT_GROUP,
        start_s=10.0,
    )
    EntityMention.objects.create(
        meeting=meeting_a,
        speaker_turn=turn_late,
        entity=entity,
        mention_text="марку",
        normalized_text="Марка / Бренд",
        category=EntityCategory.PRODUCT_GROUP,
        start_s=40.0,
    )
    first_b = EntityMention.objects.create(
        meeting=meeting_b,
        speaker_turn=turn_b,
        entity=entity,
        mention_text="Бренд",
        normalized_text="Марка / Бренд",
        category=EntityCategory.PRODUCT_GROUP,
        start_s=5.0,
    )

    response = client.get(reverse("analysis:entity_meetings", args=[entity.id]))
    assert response.status_code == 200
    content = response.content.decode()
    assert 'data-entity-meetings-panel' in content
    assert "Марка / Бренд" in content
    assert "Kickoff" in content
    assert "Follow-up" in content
    assert "No Mentions Yet" not in content
    assert f"/meetings/{meeting_a.id}/?mention={first_a.id}#turn-{turn_first.id}" in content
    assert f"/meetings/{meeting_b.id}/?mention={first_b.id}#turn-{turn_b.id}" in content
    assert f'href="/meetings/{meeting_empty.id}/"' not in content
    assert content.count('class="eqp-quote eqp-meeting"') == 2
    assert ">2×<" in content
    assert ">1×<" in content
    assert ">—<" not in content
    assert f"#turn-{turn_late.id}" not in content
    # Sorted by mention count descending: Kickoff (2×), Follow-up (1×).
    kickoff_pos = content.index("Kickoff")
    follow_up_pos = content.index("Follow-up")
    assert kickoff_pos < follow_up_pos


@pytest.mark.django_db
def test_entity_dictionary_visible_to_staff_without_membership(client) -> None:
    """Staff filter must not collapse to project__isnull via Q(x) | Q()."""
    staff = get_user_model().objects.create_user(
        email="staff@example.com",
        password="password",
        is_staff=True,
    )
    project = Project.objects.create(name="Orphan Project")
    EntityDictionary.objects.create(
        project=project,
        canonical_name="Staff Visible Entity",
        category=EntityCategory.SYSTEM,
    )
    client.force_login(staff)
    response = client.get(reverse("analysis:entity_dictionary"))
    assert response.status_code == 200
    assert "Staff Visible Entity" in response.content.decode()
    assert "No entities found in the dictionary." not in response.content.decode()


@pytest.mark.django_db
def test_entity_dictionary_filters_by_category_and_search(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    project = Project.objects.create(name="Filter Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    EntityDictionary.objects.create(
        project=project,
        canonical_name="Bitrix24",
        category=EntityCategory.SYSTEM,
        aliases=["CRM"],
    )
    EntityDictionary.objects.create(
        project=project,
        canonical_name="Procurement Report",
        category=EntityCategory.DOCUMENT,
    )

    response = client.get(reverse("analysis:entity_dictionary"))
    content = response.content.decode()
    assert response.status_code == 200
    assert "Bitrix24" in content
    assert "Procurement Report" in content
    for value, label in (
        (EntityCategory.SYSTEM, "SYS"),
        (EntityCategory.DOCUMENT, "DOC"),
        (EntityCategory.BUSINESS_PROCESS, "PROC"),
        (EntityCategory.ROLE, "ROLE"),
        (EntityCategory.REQUIREMENT, "REQ"),
        (EntityCategory.CONSTRAINT, "CON"),
        (EntityCategory.METRIC, "MET"),
        (EntityCategory.DECISION, "DEC"),
        (EntityCategory.PRODUCT_GROUP, "PROD"),
    ):
        assert f'href="?category={value}"' in content
        expected_count = 1 if value in {EntityCategory.SYSTEM, EntityCategory.DOCUMENT} else 0
        assert f"<span class=\"chip\">{label}</span><span class=\"chip-count\">{expected_count}</span>" in content
    assert '<span class="chip">All</span><span class="chip-count">2</span>' in content
    assert 'role="tooltip"' in content
    assert "Business Process" in content
    assert "chip-tip" in content
    assert 'href="?category=per"' not in content
    assert 'href="?category=org"' not in content

    filtered = client.get(
        reverse("analysis:entity_dictionary"),
        {"category": EntityCategory.SYSTEM, "sort": "mentions"},
    )
    filtered_content = filtered.content.decode()
    assert "Bitrix24" in filtered_content
    assert "Procurement Report" not in filtered_content
    assert "chip-with-count" in filtered_content
    assert 'chip-with-count on' in filtered_content or 'class="chip-with-count on"' in filtered_content
    # Active category chip toggles back to All (keeps other params).
    assert 'href="?sort=mentions"' in filtered_content
    assert f'href="?category={EntityCategory.SYSTEM}&amp;sort=mentions"' not in filtered_content
    assert f'href="?category={EntityCategory.DOCUMENT}&amp;sort=mentions"' in filtered_content

    searched = client.get(
        reverse("analysis:entity_dictionary"),
        {"q": "CRM", "category": EntityCategory.SYSTEM, "sort": "mentions"},
    )
    searched_content = searched.content.decode()
    assert "Bitrix24" in searched_content
    assert "Procurement Report" not in searched_content
    assert 'class="search-clear"' in searched_content
    assert 'aria-label="Clear search"' in searched_content
    assert 'href="?category=system&amp;sort=mentions"' in searched_content
    assert 'value="CRM"' in searched_content

    EntityDictionary.objects.create(
        project=project,
        canonical_name="Отчет по закупкам",
        category=EntityCategory.DOCUMENT,
        aliases=["Таблица"],
        description="Сводная Таблица",
    )
    cyrillic = client.get(reverse("analysis:entity_dictionary"), {"q": "отчет"})
    cyrillic_content = cyrillic.content.decode()
    assert "Отчет по закупкам" in cyrillic_content
    assert "Bitrix24" not in cyrillic_content

    alias_case = client.get(reverse("analysis:entity_dictionary"), {"q": "таблица"})
    alias_content = alias_case.content.decode()
    assert "Отчет по закупкам" in alias_content
    assert "Bitrix24" not in alias_content


@pytest.mark.django_db
def test_entity_dictionary_filters_by_project_alias_and_mentions(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    project_a = Project.objects.create(name="Alpha Project")
    project_b = Project.objects.create(name="Beta Project")
    ProjectMembership.objects.create(
        project=project_a, user=user, is_project_manager=True, display_name=user.email
    )
    ProjectMembership.objects.create(
        project=project_b, user=user, is_project_manager=True, display_name=user.email
    )
    alpha = EntityDictionary.objects.create(
        project=project_a,
        canonical_name="Alpha Entity",
        category=EntityCategory.SYSTEM,
        aliases=["CRM", "Bitrix"],
    )
    EntityDictionary.objects.create(
        project=project_b,
        canonical_name="Beta Entity",
        category=EntityCategory.DOCUMENT,
        aliases=["Report"],
    )
    EntityDictionary.objects.create(
        project=None,
        canonical_name="Global Entity",
        category=EntityCategory.ROLE,
        aliases=[],
    )
    meeting = Meeting.objects.create(project=project_a, title="Filter Mentions", sample_id="flt_m")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="turn_flt_0000",
        start_s=0.0,
        end_s=1.0,
        text="text",
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=alpha,
        mention_text="alpha",
        normalized_text="Alpha Entity",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=alpha,
        mention_text="alpha 2",
        normalized_text="Alpha Entity",
        category=EntityCategory.SYSTEM,
    )

    by_project = client.get(
        reverse("analysis:entity_dictionary"),
        {"project": [str(project_a.id)]},
    )
    by_project_body = by_project.content.decode()
    assert by_project.status_code == 200
    assert "Alpha Entity" in by_project_body
    assert "Beta Entity" not in by_project_body
    assert "Global Entity" not in by_project_body
    assert 'data-col-filter-toggle' in by_project_body
    assert 'name="project"' in by_project_body
    assert "Select all" in by_project_body
    assert "data-col-filter-all" in by_project_body
    assert 'class="col-filter-clear"' in by_project_body
    assert 'aria-label="Clear Project filter"' in by_project_body
    assert ">Clear<" in by_project_body

    by_global = client.get(
        reverse("analysis:entity_dictionary"),
        {"project": ["global"]},
    )
    by_global_body = by_global.content.decode()
    assert "Global Entity" in by_global_body
    assert "Alpha Entity" not in by_global_body

    by_alias = client.get(
        reverse("analysis:entity_dictionary"),
        {"alias": ["CRM"]},
    )
    by_alias_body = by_alias.content.decode()
    assert "Alpha Entity" in by_alias_body
    assert "Beta Entity" not in by_alias_body

    by_no_alias = client.get(
        reverse("analysis:entity_dictionary"),
        {"alias": ["__none__"]},
    )
    by_no_alias_body = by_no_alias.content.decode()
    assert "Global Entity" in by_no_alias_body
    assert "Alpha Entity" not in by_no_alias_body

    by_mentions = client.get(
        reverse("analysis:entity_dictionary"),
        {"mentions": ["2"]},
    )
    by_mentions_body = by_mentions.content.decode()
    assert "Alpha Entity" in by_mentions_body
    assert "Beta Entity" not in by_mentions_body
    assert "Global Entity" not in by_mentions_body


@pytest.mark.django_db
def test_entity_dictionary_sorts_by_column(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    project = Project.objects.create(name="Sort Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    low = EntityDictionary.objects.create(
        project=project,
        canonical_name="Alpha Entity",
        category=EntityCategory.DOCUMENT,
        aliases=["a"],
    )
    high = EntityDictionary.objects.create(
        project=project,
        canonical_name="Zeta Entity",
        category=EntityCategory.SYSTEM,
        aliases=["a", "b", "c"],
    )
    meeting = Meeting.objects.create(project=project, title="Sort Meeting", sample_id="sort_m")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="turn_sort_0000",
        start_s=0.0,
        end_s=1.0,
        text="text",
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=high,
        mention_text="zeta",
        normalized_text="Zeta Entity",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=high,
        mention_text="zeta 2",
        normalized_text="Zeta Entity",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=low,
        mention_text="alpha",
        normalized_text="Alpha Entity",
        category=EntityCategory.DOCUMENT,
    )

    asc = client.get(reverse("analysis:entity_dictionary"), {"sort": "canonical_name"})
    asc_body = asc.content.decode().split("<tbody>", 1)[1]
    assert asc_body.index("Alpha Entity") < asc_body.index("Zeta Entity")
    assert "Canonical Name ↑" in asc.content.decode()

    desc = client.get(reverse("analysis:entity_dictionary"), {"sort": "-mentions"})
    desc_body = desc.content.decode().split("<tbody>", 1)[1]
    assert desc_body.index("Zeta Entity") < desc_body.index("Alpha Entity")
    assert "Mentions ↓" in desc.content.decode()
    assert 'href="?sort=mentions"' in desc.content.decode()


@pytest.mark.django_db
def test_entity_dictionary_mention_counts_exclude_rejected(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    project = Project.objects.create(name="Active Mentions Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Active Mentions Entity",
        category=EntityCategory.SYSTEM,
        aliases=["AME"],
    )
    other = EntityDictionary.objects.create(
        project=project,
        canonical_name="Other Entity",
        category=EntityCategory.DOCUMENT,
        aliases=[],
    )
    meeting = Meeting.objects.create(
        project=project, title="Rerun Mentions", sample_id="dict_active_m"
    )
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="turn_dict_active_0000",
        start_s=0.0,
        end_s=1.0,
        text="text",
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=entity,
        mention_text="old",
        normalized_text="Active Mentions Entity",
        category=EntityCategory.SYSTEM,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=entity,
        mention_text="new",
        normalized_text="Active Mentions Entity",
        category=EntityCategory.SYSTEM,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=other,
        mention_text="other",
        normalized_text="Other Entity",
        category=EntityCategory.DOCUMENT,
    )

    response = client.get(
        reverse("analysis:entity_dictionary"),
        {"sort": "-mentions"},
    )
    assert response.status_code == 200
    body = response.content.decode()
    assert "Active Mentions Entity" in body
    assert ">1×<" in body
    assert ">2×<" not in body

    by_active = client.get(
        reverse("analysis:entity_dictionary"),
        {"mentions": ["1"]},
    )
    by_active_body = by_active.content.decode()
    assert "Active Mentions Entity" in by_active_body
    assert "Other Entity" in by_active_body

    by_inflated = client.get(
        reverse("analysis:entity_dictionary"),
        {"mentions": ["2"]},
    )
    by_inflated_body = by_inflated.content.decode()
    assert "Active Mentions Entity" not in by_inflated_body

    popup = client.get(reverse("analysis:entity_meetings", args=[entity.id]))
    assert popup.status_code == 200
    popup_body = popup.content.decode()
    assert "Rerun Mentions" in popup_body
    assert ">1×<" in popup_body
    assert ">2×<" not in popup_body


@pytest.mark.django_db
def test_entity_meetings_count_matches_dictionary_for_same_turn_repeats(client) -> None:
    user = get_user_model().objects.create_user(
        email="same-turn@example.com", password="password"
    )
    client.force_login(user)
    project = Project.objects.create(name="Same Turn Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="MLflow",
        category=EntityCategory.SYSTEM,
    )
    meeting = Meeting.objects.create(
        project=project, title="GenBI_1", sample_id="genbi_1_m"
    )
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="turn_same_turn_0001",
        start_s=10.0,
        end_s=20.0,
        text="MLflow and another MLflow in one turn",
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=entity,
        mention_text="MLflow",
        normalized_text="MLflow",
        category=EntityCategory.SYSTEM,
        start_s=10.0,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=entity,
        mention_text="MLflow",
        normalized_text="MLflow",
        category=EntityCategory.SYSTEM,
        start_s=15.0,
    )

    dict_resp = client.get(
        reverse("analysis:entity_dictionary"),
        {"q": "MLflow"},
    )
    assert dict_resp.status_code == 200
    dict_body = dict_resp.content.decode()
    assert ">2×<" in dict_body

    popup_resp = client.get(reverse("analysis:entity_meetings", args=[entity.id]))
    assert popup_resp.status_code == 200
    popup_body = popup_resp.content.decode()
    assert "GenBI_1" in popup_body
    assert ">2×<" in popup_body


@pytest.mark.django_db
def test_cleanup_orphan_entities_deletes_zero_active_only(client) -> None:
    user = get_user_model().objects.create_user(
        email="orphan-pm@example.com", password="password"
    )
    client.force_login(user)
    project = Project.objects.create(name="Orphan Cleanup Project")
    ProjectMembership.objects.create(
        project=project, user=user, is_project_manager=True, display_name=user.email
    )
    orphan = EntityDictionary.objects.create(
        project=project,
        canonical_name="Orphan Entity",
        category=EntityCategory.SYSTEM,
    )
    rejected_only = EntityDictionary.objects.create(
        project=project,
        canonical_name="Rejected Only Entity",
        category=EntityCategory.DOCUMENT,
    )
    active = EntityDictionary.objects.create(
        project=project,
        canonical_name="Active Entity",
        category=EntityCategory.ROLE,
    )
    meeting = Meeting.objects.create(
        project=project, title="Orphan Meeting", sample_id="dict_orphan_m"
    )
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="turn_dict_orphan_0000",
        start_s=0.0,
        end_s=1.0,
        text="text",
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=rejected_only,
        mention_text="old",
        normalized_text="Rejected Only Entity",
        category=EntityCategory.DOCUMENT,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        entity=active,
        mention_text="live",
        normalized_text="Active Entity",
        category=EntityCategory.ROLE,
    )

    page = client.get(reverse("analysis:entity_dictionary"))
    assert page.status_code == 200
    page_body = page.content.decode()
    assert "Delete orphans" in page_body
    assert "cleanup-orphans" in page_body
    assert "Orphan Entity" in page_body
    assert "Rejected Only Entity" in page_body
    assert "Active Entity" in page_body

    response = client.post(reverse("analysis:cleanup_orphan_entities"))
    assert response.status_code == 302
    assert response.url == reverse("analysis:entity_dictionary")

    assert not EntityDictionary.objects.filter(id=orphan.id).exists()
    assert not EntityDictionary.objects.filter(id=rejected_only.id).exists()
    assert EntityDictionary.objects.filter(id=active.id).exists()
    # Rejected mention history is preserved with entity FK cleared.
    assert (
        EntityMention.objects.filter(
            mention_text="old",
            adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
            entity__isnull=True,
        ).count()
        == 1
    )

    follow = client.get(response.url)
    assert follow.status_code == 200
    follow_body = follow.content.decode()
    assert 'id="django-flash-messages"' in follow_body
    assert "Deleted 2 orphaned entities with no active mentions." in follow_body
    assert 'data-notif-wrap' in follow_body
    assert 'data-notif-panel' in follow_body
    # Ordinary flashes must not render as page banners.
    assert 'class="flag ner-done"' not in follow_body
    assert 'style="width: 100%; padding: var(--s3); margin-bottom: var(--s2); border-radius: var(--r-md);"' not in follow_body


@pytest.mark.django_db
def test_cleanup_orphan_entities_forbidden_for_non_pm(client) -> None:
    user = get_user_model().objects.create_user(
        email="orphan-viewer@example.com", password="password"
    )
    client.force_login(user)
    project = Project.objects.create(name="Viewer Orphan Project")
    ProjectMembership.objects.create(
        project=project, user=user, display_name=user.email
    )
    EntityDictionary.objects.create(
        project=project,
        canonical_name="Viewer Orphan",
        category=EntityCategory.SYSTEM,
    )

    page = client.get(reverse("analysis:entity_dictionary"))
    assert page.status_code == 200
    assert "Delete orphans" not in page.content.decode()

    response = client.post(reverse("analysis:cleanup_orphan_entities"))
    assert response.status_code == 403
    assert EntityDictionary.objects.filter(canonical_name="Viewer Orphan").exists()


@pytest.mark.django_db
def test_entity_dictionary_shows_header_tooltips(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)

    response = client.get(reverse("analysis:entity_dictionary"))
    content = response.content.decode()

    assert response.status_code == 200
    assert 'class="th-help filter-field-lbl"' in content
    assert "Alternative names, spellings, or synonyms" in content
    assert "How many extracted mentions across meetings are linked" in content
    assert 'role="tooltip"' in content


@pytest.mark.django_db
def test_review_queue_shows_gold_badge(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    gold = _mention(needs_review=False)
    gold.mention_text = "gold mention text"
    gold.is_gold = True
    gold.save(update_fields=["mention_text", "is_gold"])

    response = client.get(reverse("analysis:review_queue"), {"scope": "all"})
    assert response.status_code == 200
    content = response.content.decode()
    assert "gold mention text" in content
    assert 'class="flag flag-gold"' in content
    assert ">Gold<" in content


@pytest.mark.django_db
def test_review_queue_max_confidence_defaults_and_filters(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    low = _mention()
    low.mention_text = "low confidence mention"
    low.confidence = 0.5
    low.save(update_fields=["mention_text", "confidence"])
    high = _mention(needs_review=True)
    high.mention_text = "high confidence mention"
    high.confidence = 0.95
    high.save(update_fields=["mention_text", "confidence"])

    url = reverse("analysis:review_queue")

    default_response = client.get(url, {"scope": "all"})
    assert default_response.status_code == 200
    assert default_response.context["max_confidence"] == "1"
    default_content = default_response.content.decode()
    assert 'name="max_confidence"' in default_content
    assert 'step="0.05"' in default_content
    assert 'min="0"' in default_content
    assert 'max="1"' in default_content
    assert "All mentions across all projects" in default_content
    assert 'href="/analysis/review/?scope=all"' not in default_content
    assert "low confidence mention" in default_content
    assert "high confidence mention" in default_content

    filtered_response = client.get(url, {"scope": "all", "max_confidence": "0.90"})
    assert filtered_response.status_code == 200
    filtered_content = filtered_response.content.decode()
    assert "Mentions matching the selected filters" in filtered_content
    assert "low confidence mention" in filtered_content
    assert "high confidence mention" not in filtered_content

    clamped_response = client.get(url, {"scope": "all", "max_confidence": "1.5"})
    assert clamped_response.status_code == 200
    assert clamped_response.context["max_confidence"] == "1"
    assert "high confidence mention" in clamped_response.content.decode()


@pytest.mark.django_db
def test_review_queue_filters_compose(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    mention.mention_text = "draft document mention"
    mention.save(update_fields=["mention_text"])
    approved = _mention(needs_review=False)
    approved.mention_text = "approved system mention"
    approved.adjudication_status = EntityMention.AdjudicationStatus.APPROVED
    approved.category = EntityCategory.SYSTEM
    approved.save(
        update_fields=[
            "mention_text",
            "adjudication_status",
            "category",
            "needs_human_review",
        ]
    )

    url = reverse("analysis:review_queue")
    response = client.get(
        url,
        {
            "scope": "all",
            "project": str(mention.meeting.project_id),
            "meeting": str(mention.meeting_id),
            "category": EntityCategory.DOCUMENT,
            "status": EntityMention.AdjudicationStatus.DRAFT,
        },
    )
    assert response.status_code == 200
    content = response.content.decode()
    assert 'name="scope" value="all"' in content
    assert 'name="project"' in content
    assert f"project={mention.meeting.project_id}" in content
    assert f"meeting={mention.meeting_id}" in content
    assert "category=document" in content
    assert "All Mentions" in content
    assert 'class="chip on"' in content
    assert 'data-filter-select-clear' in content
    assert 'aria-label="Clear project filter"' in content
    assert 'aria-label="Clear meeting filter"' in content
    assert 'aria-label="Clear category filter"' in content
    assert "Filtering mentions for meeting:" in content
    assert 'href="/analysis/review/?scope=all"' in content
    assert content.count("<button") == content.count("</button>")
    assert content.count("<div") == content.count("</div>")
    assert content.count('data-filter-select-clear') == 5
    assert '<label for="max-confidence">Max confidence</label>' in content
    assert "draft document mention" in content
    assert "approved system mention" not in content
    assert ">Clear<" in content


@pytest.mark.django_db
def test_review_queue_project_filter(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention_a = _mention()
    mention_a.mention_text = "project_a_mention"
    mention_a.save(update_fields=["mention_text"])
    mention_b = _mention()
    mention_b.mention_text = "project_b_mention"
    mention_b.save(update_fields=["mention_text"])

    url = reverse("analysis:review_queue")
    response = client.get(
        url,
        {"scope": "all", "project": str(mention_a.meeting.project_id)},
    )
    assert response.status_code == 200
    content = response.content.decode()
    assert "project_a_mention" in content
    assert "project_b_mention" not in content
    assert response.context["project_id"] == str(mention_a.meeting.project_id)
    meeting_ids = {str(m.id) for m in response.context["meetings"]}
    assert str(mention_a.meeting_id) in meeting_ids
    assert str(mention_b.meeting_id) not in meeting_ids


@pytest.mark.django_db
def test_review_queue_normalizes_invalid_filters_and_keeps_selected_meeting_title(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    mention.meeting.title = "Architecture sync"
    mention.meeting.save(update_fields=["title"])

    empty_response = client.get(
        reverse("analysis:review_queue"),
        {
            "scope": "all",
            "meeting": str(mention.meeting_id),
            "status": EntityMention.AdjudicationStatus.APPROVED,
        },
    )
    assert empty_response.status_code == 200
    assert empty_response.context["selected_meeting"] == mention.meeting
    assert "Filtering mentions for meeting: Architecture sync" in empty_response.content.decode()

    invalid_response = client.get(
        reverse("analysis:review_queue"),
        {
            "scope": "invalid",
            "project": "not-a-uuid",
            "meeting": "not-a-uuid",
            "status": "invalid",
            "category": "invalid",
        },
    )
    assert invalid_response.status_code == 200
    assert invalid_response.context["scope"] == "review"
    assert invalid_response.context["project_id"] == ""
    assert invalid_response.context["meeting_id"] == ""
    assert invalid_response.context["status"] == ""
    assert invalid_response.context["category"] == ""


@pytest.mark.django_db
def test_review_queue_htmx_action_removes_row_only_from_review_scope(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    review_mention = _mention()

    queue_html = client.get(reverse("analysis:review_queue")).content.decode()
    assert 'name="scope" value="review"' in queue_html

    removed = client.post(
        reverse("analysis:mention_action", args=[review_mention.id, "approve"]),
        {"scope": "review"},
        HTTP_HX_REQUEST="true",
    )
    assert removed.status_code == 200
    assert removed.content == b""

    all_scope_mention = _mention()
    updated = client.post(
        reverse("analysis:mention_action", args=[all_scope_mention.id, "approve"]),
        {"scope": "all"},
        HTTP_HX_REQUEST="true",
    )
    assert updated.status_code == 200
    assert f'id="mention-{all_scope_mention.id}"' in updated.content.decode()
    assert "Approved" in updated.content.decode()


@pytest.mark.django_db
def test_inline_editor_links_work_without_pending_review(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention(needs_review=False)
    mention.mention_text = "reviewed mention"
    mention.save(update_fields=["mention_text"])

    inline_url = reverse("analysis:inline_editor", args=[mention.meeting.id])

    # Review queue: PM/analyst may open inline editor without needs_human_review.
    review_response = client.get(reverse("analysis:review_queue"), {"scope": "all"})
    assert review_response.status_code == 200
    review_content = review_response.content.decode()
    assert "reviewed mention" in review_content
    assert f"{inline_url}?mention={mention.id}" in review_content

    editor_response = client.get(f"{inline_url}?mention={mention.id}")
    assert editor_response.status_code == 200
    assert "reviewed mention" in editor_response.content.decode()

    # Meeting detail header CTA stays linked even when nothing needs review.
    detail_response = client.get(reverse("meetings:detail", args=[mention.meeting.id]))
    assert detail_response.status_code == 200
    detail_content = detail_response.content.decode()
    assert "Inline editor is only for mentions that still need review" not in detail_content
    assert f'href="{inline_url}"' in detail_content
    assert "Edit mentions" in detail_content
    # Entity panel still offers per-entity Edit Inline into the editor.
    assert f"{inline_url}?mention={mention.id}" in detail_content
    assert "data-entity-edit" in detail_content


@pytest.mark.django_db
def test_inline_editor_shows_review_status_breakdown(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    draft = _mention()
    meeting = draft.meeting

    approved = EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=draft.speaker_turn,
        mention_text="approved entity",
        normalized_text="Approved entity",
        category=EntityCategory.DOCUMENT,
        pipeline_version="test-v1",
        confidence=0.9,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=draft.speaker_turn,
        mention_text="changed entity",
        normalized_text="Changed entity",
        category=EntityCategory.DOCUMENT,
        pipeline_version="test-v1",
        confidence=0.8,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.CHANGED,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=draft.speaker_turn,
        mention_text="rejected entity",
        normalized_text="Rejected entity",
        category=EntityCategory.DOCUMENT,
        pipeline_version="test-v1",
        confidence=0.4,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=draft.speaker_turn,
        mention_text="second approved",
        normalized_text="Second approved",
        category=EntityCategory.DOCUMENT,
        pipeline_version="test-v1",
        confidence=0.95,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )

    response = client.get(
        reverse("analysis:inline_editor", args=[meeting.id]),
        {"mention": str(approved.id)},
    )
    assert response.status_code == 200
    html = response.content.decode()
    assert 'aria-label="Review outcomes by status"' in html
    assert "Draft → Approved" in html
    assert "Draft → Changed" in html
    assert "Draft → Rejected" in html
    assert '<span class="review-status-count">2</span>' in html  # approved
    assert '<span class="review-status-count">1</span>' in html  # changed / rejected
    # Rejected is shown even though it is excluded from the progress ring.
    assert "Draft → Rejected" in html
    assert "Draft → Merged" not in html

@pytest.mark.django_db
def test_mention_approve_reject_and_change_actions_create_events(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()

    approve_response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "approve"]),
        HTTP_HX_REQUEST="true",
    )
    mention.refresh_from_db()
    assert approve_response.status_code == 200
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert mention.needs_human_review is False
    assert EntityMentionEvent.objects.filter(
        mention=mention,
        event_type=EntityMentionEvent.EventType.APPROVED,
    ).exists()

    reject_response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "reject"]),
        HTTP_HX_REQUEST="true",
    )
    mention.refresh_from_db()
    assert reject_response.status_code == 200
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.REJECTED

    original_mention_text = mention.mention_text
    change_response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "mention_text": "обновленный отчет",
            "normalized_text": "Обновленный отчет",
            "category": EntityCategory.DOCUMENT,
        },
        HTTP_HX_REQUEST="true",
    )
    mention.refresh_from_db()
    assert change_response.status_code == 200
    assert mention.mention_text == original_mention_text
    assert mention.normalized_text == "Обновленный отчет"
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.CHANGED
    assert EntityMentionEvent.objects.filter(
        mention=mention,
        event_type=EntityMentionEvent.EventType.CHANGED,
    ).exists()


@pytest.mark.django_db
def test_reject_marks_mention_without_deleting_row(client) -> None:
    user = get_user_model().objects.create_user(email="reject@example.com", password="password")
    client.force_login(user)
    mention = _mention()

    response = client.post(reverse("analysis:mention_action", args=[mention.id, "reject"]))

    mention.refresh_from_db()
    assert response.status_code == 302
    assert EntityMention.objects.filter(id=mention.id).exists()
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.REJECTED
    assert mention.needs_human_review is False


@pytest.mark.django_db
def test_mention_change_marks_existing_analytics_stale(client) -> None:
    user = get_user_model().objects.create_user(email="analytics@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    MeetingSummary.objects.create(meeting=mention.meeting, summary_text="Old summary")
    MeetingAnalysisState.objects.create(meeting=mention.meeting)

    response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "approve"]),
    )

    assert response.status_code == 302
    mention.meeting.analysis_state.refresh_from_db()
    assert mention.meeting.analysis_state.metadata["analytics_stale"] is True


@pytest.mark.django_db
def test_mark_all_reviewed_sets_meeting_done(client) -> None:
    user = get_user_model().objects.create_user(email="mark-all@example.com", password="password")
    client.force_login(user)
    first = _mention()
    meeting = first.meeting
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=first.speaker_turn,
        entity=first.entity,
        mention_text="другая сущность",
        normalized_text="Другая сущность",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )
    MeetingAnalysisState.objects.create(
        meeting=meeting,
        ner_status=MeetingAnalysisState.NerStatus.REVIEW,
    )

    response = client.post(reverse("analysis:mark_all_reviewed", args=[meeting.id]))

    meeting.analysis_state.refresh_from_db()
    assert response.status_code == 302
    assert EntityMention.objects.filter(meeting=meeting, needs_human_review=True).count() == 0
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.DONE


@pytest.mark.django_db
def test_manual_analytics_queues_summaries_and_rejects_legacy_contradictions(client) -> None:
    user = get_user_model().objects.create_user(email="analytics-flow@example.com", password="password")
    client.force_login(user)
    first = _mention(needs_review=False)
    meeting = first.meeting
    meeting_speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="Speaker_1")
    first.meeting_speaker = meeting_speaker
    first.adjudication_status = EntityMention.AdjudicationStatus.APPROVED
    first.save(update_fields=["meeting_speaker", "adjudication_status"])
    second_speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="Speaker_2")
    EntityMention.objects.create(
        meeting=meeting,
        meeting_speaker=second_speaker,
        speaker_turn=first.speaker_turn,
        entity=first.entity,
        mention_text="отчет",
        normalized_text="Отчет по закупкам",
        category=EntityCategory.DOCUMENT,
        needs_human_review=False,
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
    )

    summary_response = client.post(
        reverse("meetings:trigger_analytics", args=[meeting.id]),
        {"action": "summaries"},
    )
    contradiction_response = client.post(
        reverse("meetings:trigger_analytics", args=[meeting.id]),
        {"action": "contradictions"},
    )

    assert summary_response.status_code == 302
    assert contradiction_response.status_code == 302
    from apps.analysis.models import EntitySummaryRunJob

    assert EntitySummaryRunJob.objects.filter(
        meeting=meeting,
        status=EntitySummaryRunJob.Status.QUEUED,
    ).exists()


@pytest.mark.django_db
def test_inline_editor_can_link_entity_and_set_status(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    mention = _mention()
    linked_entity = EntityDictionary.objects.create(
        project=mention.meeting.project,
        canonical_name="Закупочный отчет",
        category=EntityCategory.DOCUMENT,
    )

    editor_response = client.get(reverse("analysis:inline_editor", args=[mention.meeting.id]))
    assert editor_response.status_code == 200
    editor_html = editor_response.content.decode()
    assert "Linked entity" in editor_html
    assert 'name="mention_text"' not in editor_html
    assert "Locked to transcript text" in editor_html
    # MERGED remains in the schema but is not offered as a UI status choice
    assert 'value="merged"' not in editor_html
    assert ">Merged<" not in editor_html
    assert 'id="adjudication-status-tip"' in editor_html
    assert "confirmed without edits" in editor_html

    response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "mention_text": mention.mention_text,
            "normalized_text": "Закупочный отчет",
            "category": EntityCategory.DOCUMENT,
            "entity_id": str(linked_entity.id),
            "adjudication_status": EntityMention.AdjudicationStatus.APPROVED,
        },
    )

    mention.refresh_from_db()
    assert response.status_code == 302
    assert mention.entity == linked_entity
    assert mention.normalized_text == "Закупочный отчет"
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert mention.needs_human_review is False


@pytest.mark.django_db
def test_inline_editor_relink_copies_selected_entity_category(client) -> None:
    user = get_user_model().objects.create_user(
        email="relink-cat@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    system_entity = EntityDictionary.objects.create(
        project=mention.meeting.project,
        canonical_name="CRM",
        category=EntityCategory.SYSTEM,
    )

    # Real Save form always posts Category; a newly chosen entity wins.
    response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "normalized_text": mention.normalized_text,
            "category": EntityCategory.DOCUMENT,
            "entity_id": str(system_entity.id),
            "adjudication_status": EntityMention.AdjudicationStatus.APPROVED,
        },
    )

    mention.refresh_from_db()
    assert response.status_code == 302
    assert mention.entity_id == system_entity.id
    assert mention.category == EntityCategory.SYSTEM
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.APPROVED
    assert mention.needs_human_review is False


@pytest.mark.django_db
def test_inline_editor_relink_without_category_field_still_syncs(client) -> None:
    user = get_user_model().objects.create_user(
        email="relink-nocat@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    system_entity = EntityDictionary.objects.create(
        project=mention.meeting.project,
        canonical_name="Access control",
        category=EntityCategory.SYSTEM,
    )

    response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "normalized_text": mention.normalized_text,
            "entity_id": str(system_entity.id),
            "adjudication_status": EntityMention.AdjudicationStatus.CHANGED,
        },
    )

    mention.refresh_from_db()
    assert response.status_code == 302
    assert mention.entity_id == system_entity.id
    assert mention.category == EntityCategory.SYSTEM
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.CHANGED


@pytest.mark.django_db
def test_inline_editor_category_change_relinks_dictionary_entry(client) -> None:
    user = get_user_model().objects.create_user(
        email="recat@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    original_entity_id = mention.entity_id
    original_name = mention.entity.canonical_name

    response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "normalized_text": mention.normalized_text,
            "category": EntityCategory.SYSTEM,
            "entity_id": str(mention.entity_id),
            "adjudication_status": EntityMention.AdjudicationStatus.CHANGED,
        },
    )

    mention.refresh_from_db()
    assert response.status_code == 302
    assert mention.category == EntityCategory.SYSTEM
    assert mention.entity_id != original_entity_id
    assert mention.entity.canonical_name == original_name
    assert mention.entity.category == EntityCategory.SYSTEM
    assert mention.entity.project_id == mention.meeting.project_id
    assert mention.entity.source == "manual"


@pytest.mark.django_db
def test_inline_editor_category_change_reuses_existing_dictionary_entry(client) -> None:
    user = get_user_model().objects.create_user(
        email="recat-reuse@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    existing = EntityDictionary.objects.create(
        project=mention.meeting.project,
        canonical_name=mention.entity.canonical_name,
        category=EntityCategory.SYSTEM,
        source="manual",
        canonicalization_method="manual",
    )

    response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "normalized_text": mention.normalized_text,
            "category": EntityCategory.SYSTEM,
            "entity_id": str(mention.entity_id),
            "adjudication_status": EntityMention.AdjudicationStatus.CHANGED,
        },
    )

    mention.refresh_from_db()
    assert response.status_code == 302
    assert mention.entity_id == existing.id
    assert mention.category == EntityCategory.SYSTEM
    assert (
        EntityDictionary.objects.filter(
            project=mention.meeting.project,
            canonical_name=existing.canonical_name,
            category=EntityCategory.SYSTEM,
        ).count()
        == 1
    )


@pytest.mark.django_db
def test_inline_editor_unlink_keeps_category(client) -> None:
    user = get_user_model().objects.create_user(
        email="unlink@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    original_category = mention.category

    response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "normalized_text": mention.normalized_text,
            "category": original_category,
            "entity_id": "",
            "adjudication_status": EntityMention.AdjudicationStatus.CHANGED,
        },
    )

    mention.refresh_from_db()
    assert response.status_code == 302
    assert mention.entity is None
    assert mention.category == original_category


@pytest.mark.django_db
def test_inline_editor_invalid_entity_id_rejects_entire_change(client) -> None:
    user = get_user_model().objects.create_user(
        email="bad-entity@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    original_entity_id = mention.entity_id
    original_text = mention.normalized_text
    original_status = mention.adjudication_status

    response = client.post(
        reverse("analysis:mention_action", args=[mention.id, "change"]),
        {
            "normalized_text": "should not apply",
            "category": EntityCategory.SYSTEM,
            "entity_id": "00000000-0000-0000-0000-000000000000",
            "adjudication_status": EntityMention.AdjudicationStatus.APPROVED,
        },
    )

    mention.refresh_from_db()
    assert response.status_code == 400
    assert mention.entity_id == original_entity_id
    assert mention.normalized_text == original_text
    assert mention.category == EntityCategory.DOCUMENT
    assert mention.adjudication_status == original_status
    assert mention.needs_human_review is True


@pytest.mark.django_db
def test_inline_editor_save_form_has_category_and_unused_entities(client) -> None:
    user = get_user_model().objects.create_user(
        email="editor-form@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    unused = EntityDictionary.objects.create(
        project=mention.meeting.project,
        canonical_name="Unused CRM",
        category=EntityCategory.SYSTEM,
    )
    global_entity = EntityDictionary.objects.create(
        project=None,
        canonical_name="Global role",
        category=EntityCategory.ROLE,
    )

    editor_response = client.get(
        reverse("analysis:inline_editor", args=[mention.meeting.id])
    )
    assert editor_response.status_code == 200
    html = editor_response.content.decode()
    form_start = html.index('id="mep-change-form"')
    form_end = html.index("</form>", form_start)
    change_form = html[form_start:form_end]
    assert 'name="category"' in change_form
    assert 'name="entity_id"' in change_form

    entity_ids = {str(entity.id) for entity in editor_response.context["entities"]}
    assert str(unused.id) in entity_ids
    assert str(global_entity.id) in entity_ids
    assert str(unused.id) in change_form
    assert str(global_entity.id) in change_form


@pytest.mark.django_db
def test_create_and_link_entity_creates_dictionary_and_links(client) -> None:
    user = get_user_model().objects.create_user(
        email="create-link@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    mention.normalized_text = "Hugging Face"
    mention.category = EntityCategory.SYSTEM
    mention.entity = None
    mention.save(update_fields=["normalized_text", "category", "entity", "updated_at"])

    url = reverse("analysis:create_and_link_entity", args=[mention.id])
    response = client.post(
        url,
        {
            "canonical_name": "Hugging Face",
            "category": EntityCategory.SYSTEM,
        },
    )

    mention.refresh_from_db()
    assert response.status_code == 302
    assert mention.entity is not None
    assert mention.entity.canonical_name == "Hugging Face"
    assert mention.entity.category == EntityCategory.SYSTEM
    assert mention.category == EntityCategory.SYSTEM
    assert mention.normalized_text == "Hugging Face"
    assert mention.entity.project_id == mention.meeting.project_id
    assert mention.entity.source == "manual"
    assert mention.entity.canonicalization_method == "manual"
    assert mention.mention_text in (mention.entity.aliases or [])
    assert "Hugging Face" in (mention.entity.aliases or [])
    assert EntityMentionEvent.objects.filter(
        mention=mention,
        event_type=EntityMentionEvent.EventType.CHANGED,
    ).exists()

    editor = client.get(response.url)
    assert editor.status_code == 200
    html = editor.content.decode()
    assert "Create &amp; link" in html or "Create & link" in html
    assert "System · Hugging Face" in html
    assert "Create new dictionary link" in html
    assert 'class="mep-cats"' not in html
    assert 'name="category"' in html
    # Create row order matches Linked entity labels: Category · Name
    create_row_idx = html.index('class="mep-create-row"')
    category_idx = html.index('name="category"', create_row_idx)
    name_idx = html.index('name="canonical_name"', create_row_idx)
    assert category_idx < name_idx


@pytest.mark.django_db
def test_create_and_link_entity_reuses_existing(client) -> None:
    user = get_user_model().objects.create_user(
        email="reuse-link@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    existing = EntityDictionary.objects.create(
        project=mention.meeting.project,
        canonical_name="Hugging Face",
        category=EntityCategory.SYSTEM,
        source="manual",
        canonicalization_method="manual",
        aliases=["HF"],
    )
    mention.entity = None
    mention.save(update_fields=["entity", "updated_at"])

    url = reverse("analysis:create_and_link_entity", args=[mention.id])
    first = client.post(
        url,
        {"canonical_name": "Hugging Face", "category": EntityCategory.SYSTEM},
    )
    second = client.post(
        url,
        {"canonical_name": "Hugging Face", "category": EntityCategory.SYSTEM},
    )

    mention.refresh_from_db()
    assert first.status_code == 302
    assert second.status_code == 302
    assert (
        EntityDictionary.objects.filter(
            project=mention.meeting.project,
            canonical_name="Hugging Face",
            category=EntityCategory.SYSTEM,
        ).count()
        == 1
    )
    assert mention.entity_id == existing.id
    existing.refresh_from_db()
    assert mention.mention_text in (existing.aliases or [])


@pytest.mark.django_db
def test_create_and_link_entity_validation(client) -> None:
    user = get_user_model().objects.create_user(
        email="validate-link@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    url = reverse("analysis:create_and_link_entity", args=[mention.id])

    empty_name = client.post(
        url, {"canonical_name": "  ", "category": EntityCategory.SYSTEM}
    )
    bad_category = client.post(
        url, {"canonical_name": "Hugging Face", "category": "not_a_category"}
    )

    assert empty_name.status_code == 400
    assert bad_category.status_code == 400


@pytest.mark.django_db
def test_create_and_link_entity_forbidden_without_review_rights(client) -> None:
    from apps.projects.models import ProjectMemberRole

    analyst = get_user_model().objects.create_user(
        email="analyst-create-link@example.com", password="password"
    )
    project = Project.objects.create(name="Analyst Create Link Scope")
    role = ProjectMemberRole.objects.get(project=project, code="analyst")
    ProjectMembership.objects.create(project=project, user=analyst, role=role)
    mention = _mention()
    mention.meeting.project = project
    mention.meeting.save(update_fields=["project"])

    client.force_login(analyst)
    response = client.post(
        reverse("analysis:create_and_link_entity", args=[mention.id]),
        {"canonical_name": "Hugging Face", "category": EntityCategory.SYSTEM},
    )
    assert response.status_code == 403


@pytest.mark.django_db
def test_speaker_quotes_partial_render(client) -> None:
    user = get_user_model().objects.create_user(email="spk-quotes@example.com", password="password")
    client.force_login(user)
    mention = _mention(needs_review=False)
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=mention.meeting,
        local_label="Speaker_1",
    )
    mention.meeting_speaker = meeting_speaker
    mention.speaker_turn.meeting_speaker = meeting_speaker
    mention.speaker_turn.save(update_fields=["meeting_speaker"])
    mention.save(update_fields=["meeting_speaker"])

    response = client.get(
        reverse(
            "meetings:speaker_quotes",
            args=[mention.meeting.id, meeting_speaker.id],
        ),
        HTTP_HX_REQUEST="true",
    )

    assert response.status_code == 200
    content = response.content.decode()
    assert "Quotes" in content
    assert "Speaker_1" in content
    assert "Named entities" in content
    assert "отчет по закупкам" in content or "Нужно обновить" in content
    assert "eqp-hit" in content or "eqp-text" in content


@pytest.mark.django_db
def test_speaker_quotes_are_chronological_even_with_null_start(client) -> None:
    user = get_user_model().objects.create_user(email="spk-order@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
    )
    early_turn = SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_turn_id="turn_order_early",
        start_s=285.6,
        end_s=340.0,
        text="анализ ДВХ в Кубе уже на бардах",
    )
    late_turn = SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_turn_id="turn_order_late",
        start_s=344.6,
        end_s=360.0,
        text="попросим Юлю пройтись",
    )
    EntityMention.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        speaker_turn=late_turn,
        mention_text="Юлю",
        normalized_text="Юля",
        category=EntityCategory.ROLE,
        pipeline_version="test-v1",
        confidence=0.9,
        needs_human_review=False,
        start_s=344.6,
    )
    # Null start_s must still sort by the turn timeline (before the later quote).
    EntityMention.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        speaker_turn=early_turn,
        mention_text="бардах",
        normalized_text="барды",
        category=EntityCategory.SYSTEM,
        pipeline_version="test-v1",
        confidence=0.9,
        needs_human_review=False,
        start_s=None,
    )
    EntityMention.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        speaker_turn=early_turn,
        mention_text="ДВХ",
        normalized_text="ДВХ",
        category=EntityCategory.SYSTEM,
        pipeline_version="test-v1",
        confidence=0.9,
        needs_human_review=False,
        start_s=285.6,
    )

    response = client.get(
        reverse("meetings:speaker_quotes", args=[meeting.id, meeting_speaker.id]),
        HTTP_HX_REQUEST="true",
    )

    assert response.status_code == 200
    content = response.content.decode()
    assert content.index("ДВХ") < content.index("бардах") < content.index("Юлю")


@pytest.mark.django_db
def test_speaker_quotes_empty_state(client) -> None:
    user = get_user_model().objects.create_user(email="spk-empty@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_2",
    )

    response = client.get(
        reverse("meetings:speaker_quotes", args=[meeting.id, meeting_speaker.id]),
        HTTP_HX_REQUEST="true",
    )

    assert response.status_code == 200
    content = response.content.decode()
    assert "No named-entity quotes found for this speaker." in content


@pytest.mark.django_db
def test_speakers_page_has_quotes_triggers(client) -> None:
    user = get_user_model().objects.create_user(email="spk-page@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
    )

    response = client.get(reverse("meetings:speakers", args=[meeting.id]))
    assert response.status_code == 200
    content = response.content.decode()
    assert "speaker-quotes-trigger" in content
    assert f"/meetings/{meeting.id}/speakers/{meeting_speaker.id}/quotes/" in content
    assert 'id="entity-quotes-panel"' in content
    assert f'data-meeting-url="/meetings/{meeting.id}/"' in content


@pytest.mark.django_db
def test_meeting_speakers_identification_flow(client) -> None:
    user = get_user_model().objects.create_user(email="speaker@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
    )
    project_speaker = Speaker.objects.create(
        project=meeting.project,
        display_name="Ivan Speaker",
    )
    membership, _ = ProjectMembership.objects.get_or_create(
        project=meeting.project,
        user=user,
        defaults={"display_name": "Ivan Speaker", "is_project_manager": True},
    )
    membership.speaker = None
    membership.display_name = "Ivan Speaker"
    membership.is_project_manager = True
    membership.save(update_fields=["speaker", "display_name", "is_project_manager"])

    page_response = client.get(reverse("meetings:speakers", args=[meeting.id]))
    assert page_response.status_code == 200
    assert "Speaker Identification" in page_response.content.decode()

    response = client.post(
        reverse("meetings:speakers", args=[meeting.id]),
        {
            "meeting_speaker_id": str(meeting_speaker.id),
            "speaker_id": str(project_speaker.id),
            "user_id": str(user.id),
        },
    )

    meeting_speaker.refresh_from_db()
    project_speaker.refresh_from_db()
    membership.refresh_from_db()
    assert response.status_code == 302
    assert meeting_speaker.speaker == project_speaker
    assert meeting_speaker.project_membership == membership
    assert meeting_speaker.is_identified is True
    assert project_speaker.user == user
    assert membership.speaker == project_speaker


@pytest.mark.django_db
def test_project_team_heals_speaker_links_from_user(client) -> None:
    user = get_user_model().objects.create_user(email="teamheal@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    membership = ProjectMembership.objects.get(project=meeting.project, user=user)
    membership.speaker = None
    membership.is_project_manager = True
    membership.save(update_fields=["speaker", "is_project_manager"])

    project_speaker = Speaker.objects.create(
        project=meeting.project,
        display_name="Healed Speaker",
        user=user,
    )
    MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_3",
        speaker=project_speaker,
        is_identified=True,
    )

    response = client.get(reverse("projects:team", args=[meeting.project.id]))
    assert response.status_code == 200
    content = response.content.decode()
    assert "Healed Speaker" in content
    assert "1 meetings" in content
    assert "Not linked" not in content

    membership.refresh_from_db()
    assert membership.speaker == project_speaker
    meeting_speaker = MeetingSpeaker.objects.get(meeting=meeting, local_label="Speaker_3")
    assert meeting_speaker.project_membership == membership


@pytest.mark.django_db
def test_project_team_member_meetings_panel(client) -> None:
    user = get_user_model().objects.create_user(email="teampanel@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    meeting.title = "Kickoff Sync"
    meeting.save(update_fields=["title"])
    membership = ProjectMembership.objects.get(project=meeting.project, user=user)
    membership.is_project_manager = True
    membership.save(update_fields=["is_project_manager"])

    project_speaker = Speaker.objects.create(
        project=meeting.project,
        display_name="Panel Speaker",
        user=user,
    )
    membership.speaker = project_speaker
    membership.save(update_fields=["speaker"])
    MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
        speaker=project_speaker,
        project_membership=membership,
        is_identified=True,
    )

    team_page = client.get(reverse("projects:team", args=[meeting.project.id]))
    assert team_page.status_code == 200
    team_content = team_page.content.decode()
    assert 'id="member-meetings-panel"' in team_content
    assert reverse("projects:member_meetings", args=[meeting.project.id, membership.id]) in team_content
    assert "Back to Meeting" not in team_content

    from_meeting_page = client.get(
        reverse("projects:team", args=[meeting.project.id]),
        {"from_meeting": str(meeting.id)},
    )
    assert from_meeting_page.status_code == 200
    from_meeting_content = from_meeting_page.content.decode()
    assert "Back to Meeting" in from_meeting_content
    assert reverse("meetings:detail", args=[meeting.id]) in from_meeting_content

    panel = client.get(
        reverse("projects:member_meetings", args=[meeting.project.id, membership.id])
    )
    assert panel.status_code == 200
    content = panel.content.decode()
    assert 'data-member-meetings-panel' in content
    assert "Kickoff Sync" in content
    assert "Speaker" in content
    assert reverse("meetings:detail", args=[meeting.id]) in content
    assert 'class="eqp-quote eqp-meeting"' in content


@pytest.mark.django_db
def test_meeting_export_jsonl_and_csv(client) -> None:
    user = get_user_model().objects.create_user(email="export@example.com", password="password")
    client.force_login(user)
    mention = _mention(needs_review=False)
    mention.adjudication_status = EntityMention.AdjudicationStatus.APPROVED
    mention.save(update_fields=["adjudication_status"])

    jsonl_response = client.get(
        reverse("meetings:export", args=[mention.meeting.id]),
        {"format": "jsonl", "scope": "approved"},
    )
    assert jsonl_response.status_code == 200
    assert jsonl_response["Content-Disposition"].endswith('.jsonl"')
    assert '"mention_text": "отчет по закупкам"' in jsonl_response.content.decode()

    csv_response = client.get(
        reverse("meetings:export", args=[mention.meeting.id]),
        {"format": "csv", "scope": "approved"},
    )
    assert csv_response.status_code == 200
    assert "mention_text" in csv_response.content.decode().splitlines()[0]
    assert "отчет по закупкам" in csv_response.content.decode()


@pytest.mark.django_db
def test_meeting_export_transcript_jsonl(client) -> None:
    user = get_user_model().objects.create_user(
        email="export-transcript@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention(needs_review=False)
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=mention.meeting,
        local_label="Speaker_1",
    )
    mention.speaker_turn.meeting_speaker = meeting_speaker
    mention.speaker_turn.save(update_fields=["meeting_speaker"])

    detail = client.get(reverse("meetings:detail", args=[mention.meeting.id]))
    assert detail.status_code == 200
    detail_html = detail.content.decode()
    assert "kind=transcript" in detail_html
    assert "scope=approved" in detail_html
    assert "Export entities" in detail_html
    assert "ep-export-entities" in detail_html
    assert "meet-export-menu" in detail_html
    assert detail_html.index("data-transcript-search") < detail_html.index("meet-export-menu")
    assert "transcript-export-btn" in detail_html
    assert "Export transcript JSONL" in detail_html
    assert "Export transcript TXT" in detail_html
    assert "format=txt" in detail_html
    assert "Export JSONL" not in detail_html
    assert "Export TXT" not in detail_html

    list_response = client.get(reverse("meetings:list"))
    assert list_response.status_code == 200
    list_html = list_response.content.decode()
    assert "scope=approved" in list_html
    assert "kind=transcript" in list_html
    assert "Export approved entities" in list_html
    assert "Export transcript JSONL" in list_html
    assert "Export transcript TXT" in list_html

    response = client.get(
        reverse("meetings:export", args=[mention.meeting.id]),
        {"format": "jsonl", "kind": "transcript"},
    )
    assert response.status_code == 200
    assert response["Content-Disposition"].endswith('-transcript.jsonl"')
    body = response.content.decode()
    assert '"text": "Нужно обновить отчет по закупкам"' in body
    assert '"speaker": "Speaker_1"' in body
    assert body.strip() != ""

    txt_response = client.get(
        reverse("meetings:export", args=[mention.meeting.id]),
        {"format": "txt", "kind": "transcript"},
    )
    assert txt_response.status_code == 200
    assert txt_response["Content-Type"].startswith("text/plain")
    assert txt_response["Content-Disposition"].endswith('-transcript.txt"')
    txt_body = txt_response.content.decode()
    assert "Speaker_1:" in txt_body
    assert "[00:00:00] Нужно обновить отчет по закупкам" in txt_body


def test_render_transcript_txt_groups_turns_by_speaker() -> None:
    from apps.meetings.transcript_export import render_transcript_export

    text = render_transcript_export(
        [
            {"speaker": "A", "start_time": 0, "text": "hello"},
            {"speaker": "A", "start_time": 5.4, "text": "again"},
            {"speaker": "B", "start_time": 3661, "text": "later"},
        ],
        "txt",
    )
    assert text == (
        "A:\n"
        "[00:00:00] hello\n"
        "[00:00:05] again\n"
        "\n"
        "B:\n"
        "[01:01:01] later\n"
    )


@pytest.mark.django_db
def test_meeting_export_approved_empty_redirects(client) -> None:
    user = get_user_model().objects.create_user(
        email="export-empty@example.com", password="password"
    )
    client.force_login(user)
    meeting = _meeting()

    response = client.get(
        reverse("meetings:export", args=[meeting.id]),
        {"format": "jsonl", "scope": "approved"},
    )
    assert response.status_code == 302
    assert response.url == reverse("meetings:detail", args=[meeting.id])


@pytest.mark.django_db
def test_bulk_export_only_selected_meetings(client) -> None:
    user = get_user_model().objects.create_user(email="bulk@example.com", password="password")
    client.force_login(user)
    first = _mention(needs_review=False)
    first.adjudication_status = EntityMention.AdjudicationStatus.APPROVED
    first.save(update_fields=["adjudication_status"])
    second = _mention(needs_review=False)
    second.mention_text = "выбранная сущность"
    second.adjudication_status = EntityMention.AdjudicationStatus.APPROVED
    second.save(update_fields=["mention_text", "adjudication_status"])
    third = _mention(needs_review=False)
    third.mention_text = "невыбранная сущность"
    third.adjudication_status = EntityMention.AdjudicationStatus.APPROVED
    third.save(update_fields=["mention_text", "adjudication_status"])

    response = client.post(
        reverse("meetings:bulk_export"),
        {
            "meeting_ids": [str(first.meeting.id), str(second.meeting.id)],
            "format": "jsonl",
            "scope": "approved",
        },
    )

    assert response.status_code == 200
    content = response.content.decode()
    assert "отчет по закупкам" in content
    assert "выбранная сущность" in content
    assert "невыбранная сущность" not in content


@pytest.mark.django_db
def test_ambiguous_speaker_segments_render(client) -> None:
    user = get_user_model().objects.create_user(email="ambiguous@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
    )
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_turn_id="turn_ambiguous_0000",
        start_s=0,
        end_s=2,
        text="Ambiguous speech",
    )
    segment = TranscriptSegment.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_segment_id="seg_1",
        start_s=0,
        end_s=2,
        text="Ambiguous speech",
        speaker_second="Speaker_2",
        prob_second=0.42,
    )
    SpeakerTurnSegment.objects.create(
        speaker_turn=turn,
        transcript_segment=segment,
        position=0,
    )

    detail_response = client.get(reverse("meetings:detail", args=[meeting.id]))
    speakers_response = client.get(reverse("meetings:speakers", args=[meeting.id]))
    speakers_content = speakers_response.content.decode()

    assert detail_response.status_code == 200
    assert "ambiguous: Speaker_2" in detail_response.content.decode()
    assert detail_response.status_code == 200
    assert "ambiguous: Speaker_2" in detail_response.content.decode()
    assert speakers_response.status_code == 200
    assert "1 ambiguous" in speakers_content
    assert "data-ambiguous-pager" in speakers_content
    assert "data-ambiguous-prev" not in speakers_content
    assert "data-ambiguous-next" not in speakers_content
    assert f'href="/meetings/{meeting.id}/#turn-{turn.id}"' in speakers_content
    assert "Open this segment on the meeting page" in speakers_content


@pytest.mark.django_db
def test_ambiguous_segments_pager_when_multiple(client) -> None:
    user = get_user_model().objects.create_user(email="ambiguous-pager@example.com", password="password")
    client.force_login(user)
    meeting = _meeting()
    meeting_speaker = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
    )
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=meeting_speaker,
        source_turn_id="turn_ambiguous_many",
        start_s=0,
        end_s=30,
        text="Many ambiguous segments",
    )
    for index, speaker_second in enumerate(("Speaker_2", "Speaker_3", "Speaker_4"), start=1):
        segment = TranscriptSegment.objects.create(
            meeting=meeting,
            meeting_speaker=meeting_speaker,
            source_segment_id=f"seg_{index}",
            start_s=index * 10,
            end_s=index * 10 + 2,
            text=f"Ambiguous speech {index}",
            speaker_second=speaker_second,
            prob_second=0.04,
        )
        SpeakerTurnSegment.objects.create(
            speaker_turn=turn,
            transcript_segment=segment,
            position=index - 1,
        )

    speakers_response = client.get(reverse("meetings:speakers", args=[meeting.id]))
    content = speakers_response.content.decode()

    assert speakers_response.status_code == 200
    assert "3 ambiguous" in content
    assert "1/3" in content
    assert "data-ambiguous-prev" in content
    assert "data-ambiguous-next" in content
    assert content.count("data-ambiguous-item") == 3
    assert content.count("ambiguous-seg is-hidden") == 2
    assert content.count(f'href="/meetings/{meeting.id}/#turn-{turn.id}"') == 3
    assert "second Speaker_2" in content
    assert "second Speaker_3" in content
    assert "second Speaker_4" in content
    assert "is-scrollable" not in content


@pytest.mark.django_db
def test_bulk_review_creates_audit_events(client) -> None:
    user = get_user_model().objects.create_user(email="test@example.com", password="password")
    client.force_login(user)
    first = _mention()
    second = _mention()

    response = client.post(
        reverse("analysis:bulk_review"),
        {
            "action": "approve",
            "mention_ids": [str(first.id), str(second.id)],
        },
    )
    assert response.status_code == 302
    assert EntityMention.objects.filter(
        adjudication_status=EntityMention.AdjudicationStatus.APPROVED,
        needs_human_review=False,
    ).count() == 2
    assert EntityMentionEvent.objects.filter(
        event_type=EntityMentionEvent.EventType.BULK_REVIEWED
    ).count() == 2


def _second_mention_same_entity(
    first: EntityMention,
    *,
    linked: bool = True,
    rejected: bool = False,
    mention_text: str | None = None,
    turn_suffix: str = "0001",
) -> EntityMention:
    turn = SpeakerTurn.objects.create(
        meeting=first.meeting,
        source_turn_id=f"turn_web_test_meeting_{turn_suffix}",
        start_s=10.0,
        end_s=15.0,
        text="Повторно смотрим отчет по закупкам",
    )
    text = mention_text or first.mention_text
    return EntityMention.objects.create(
        meeting=first.meeting,
        speaker_turn=turn,
        entity=first.entity if linked else None,
        mention_text=text,
        normalized_text=first.normalized_text if not linked else first.normalized_text,
        category=first.category,
        pipeline_version="test-v1",
        confidence=0.6,
        needs_human_review=True,
        adjudication_status=(
            EntityMention.AdjudicationStatus.REJECTED
            if rejected
            else EntityMention.AdjudicationStatus.DRAFT
        ),
        context_evidence="Повторно смотрим",
    )


@pytest.mark.django_db
def test_detail_shows_bulk_category_controls_for_editor(client) -> None:
    user = get_user_model().objects.create_user(
        email="bulk-ui@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    _second_mention_same_entity(mention)

    response = client.get(reverse("meetings:detail", args=[mention.meeting.id]))
    assert response.status_code == 200
    html = response.content.decode()
    assert "data-entity-bulk-category" in html
    assert "data-bulk-category-modal" in html
    assert "Change category for all occurrences" in html
    assert "Apply to all" in html
    assert reverse(
        "analysis:bulk_recategorize_entity", args=[mention.meeting.id]
    ) in html


@pytest.mark.django_db
def test_detail_hides_bulk_category_controls_for_readonly(client) -> None:
    from apps.projects.models import ProjectMemberRole

    mention = _mention()
    viewer = get_user_model().objects.create_user(
        email="bulk-viewer@example.com", password="password"
    )
    role = ProjectMemberRole.objects.get(
        project=mention.meeting.project, code="viewer_full"
    )
    ProjectMembership.objects.create(
        project=mention.meeting.project, user=viewer, role=role
    )
    client.force_login(viewer)

    response = client.get(reverse("meetings:detail", args=[mention.meeting.id]))
    assert response.status_code == 200
    html = response.content.decode()
    assert "data-entity-bulk-category" not in html
    assert "data-bulk-category-modal" not in html


@pytest.mark.django_db
def test_bulk_recategorize_updates_all_active_occurrences(client) -> None:
    from apps.meetings.views import _mention_entity_key

    user = get_user_model().objects.create_user(
        email="bulk-ok@example.com", password="password"
    )
    client.force_login(user)
    linked = _mention()
    unlinked = _second_mention_same_entity(linked, linked=False, turn_suffix="u1")
    neighbor = EntityMention.objects.create(
        meeting=linked.meeting,
        speaker_turn=SpeakerTurn.objects.create(
            meeting=linked.meeting,
            source_turn_id="turn_neighbor",
            start_s=20.0,
            end_s=25.0,
            text="CRM система",
        ),
        entity=EntityDictionary.objects.create(
            project=linked.meeting.project,
            canonical_name="CRM",
            category=EntityCategory.SYSTEM,
        ),
        mention_text="CRM",
        normalized_text="CRM",
        category=EntityCategory.SYSTEM,
        pipeline_version="test-v1",
        confidence=0.9,
        needs_human_review=True,
    )
    rejected = _second_mention_same_entity(
        linked, rejected=True, turn_suffix="r1"
    )
    entity_key = _mention_entity_key(linked)
    original_entity_id = linked.entity_id
    original_name = linked.entity.canonical_name

    response = client.post(
        reverse("analysis:bulk_recategorize_entity", args=[linked.meeting.id]),
        {
            "entity_key": entity_key,
            "category": EntityCategory.SYSTEM,
            "expected_count": "2",
        },
    )

    assert response.status_code == 302
    linked.refresh_from_db()
    unlinked.refresh_from_db()
    neighbor.refresh_from_db()
    rejected.refresh_from_db()

    assert linked.category == EntityCategory.SYSTEM
    assert unlinked.category == EntityCategory.SYSTEM
    assert linked.entity_id != original_entity_id
    assert linked.entity.canonical_name == original_name
    assert linked.entity.category == EntityCategory.SYSTEM
    assert linked.entity.project_id == linked.meeting.project_id
    assert linked.entity.source == "manual"
    assert unlinked.entity_id == linked.entity_id
    assert linked.adjudication_status == EntityMention.AdjudicationStatus.CHANGED
    assert unlinked.adjudication_status == EntityMention.AdjudicationStatus.CHANGED
    assert linked.needs_human_review is False
    assert unlinked.needs_human_review is False

    assert neighbor.category == EntityCategory.SYSTEM
    assert neighbor.mention_text == "CRM"
    assert neighbor.needs_human_review is True
    assert rejected.category == EntityCategory.DOCUMENT
    assert rejected.adjudication_status == EntityMention.AdjudicationStatus.REJECTED

    events = EntityMentionEvent.objects.filter(
        mention_id__in=[linked.id, unlinked.id],
        event_type=EntityMentionEvent.EventType.CHANGED,
    )
    assert events.count() == 2
    for event in events:
        assert event.metadata.get("bulk_action") == "recategorize"
        assert event.metadata.get("new_category") == EntityCategory.SYSTEM


@pytest.mark.django_db
def test_bulk_recategorize_reuses_existing_dictionary_entry(client) -> None:
    from apps.meetings.views import _mention_entity_key

    user = get_user_model().objects.create_user(
        email="bulk-reuse@example.com", password="password"
    )
    client.force_login(user)
    first = _mention()
    second = _second_mention_same_entity(first, turn_suffix="reuse")
    existing = EntityDictionary.objects.create(
        project=first.meeting.project,
        canonical_name=first.entity.canonical_name,
        category=EntityCategory.SYSTEM,
        source="manual",
        canonicalization_method="manual",
    )
    entity_key = _mention_entity_key(first)

    response = client.post(
        reverse("analysis:bulk_recategorize_entity", args=[first.meeting.id]),
        {
            "entity_key": entity_key,
            "category": EntityCategory.SYSTEM,
            "expected_count": "2",
        },
    )

    assert response.status_code == 302
    first.refresh_from_db()
    second.refresh_from_db()
    assert first.entity_id == existing.id
    assert second.entity_id == existing.id
    assert (
        EntityDictionary.objects.filter(
            project=first.meeting.project,
            canonical_name=existing.canonical_name,
            category=EntityCategory.SYSTEM,
        ).count()
        == 1
    )


@pytest.mark.django_db
def test_bulk_recategorize_rejects_unknown_key_and_invalid_category(client) -> None:
    from apps.meetings.views import _mention_entity_key

    user = get_user_model().objects.create_user(
        email="bulk-err@example.com", password="password"
    )
    client.force_login(user)
    mention = _mention()
    entity_key = _mention_entity_key(mention)
    original_category = mention.category
    original_entity_id = mention.entity_id

    unknown = client.post(
        reverse("analysis:bulk_recategorize_entity", args=[mention.meeting.id]),
        {
            "entity_key": "metric:does-not-exist",
            "category": EntityCategory.SYSTEM,
            "expected_count": "1",
        },
    )
    bad_category = client.post(
        reverse("analysis:bulk_recategorize_entity", args=[mention.meeting.id]),
        {
            "entity_key": entity_key,
            "category": "not-a-category",
            "expected_count": "1",
        },
    )
    stale = client.post(
        reverse("analysis:bulk_recategorize_entity", args=[mention.meeting.id]),
        {
            "entity_key": entity_key,
            "category": EntityCategory.SYSTEM,
            "expected_count": "99",
        },
    )

    mention.refresh_from_db()
    assert unknown.status_code == 302
    assert bad_category.status_code == 400
    assert stale.status_code == 302
    assert mention.category == original_category
    assert mention.entity_id == original_entity_id
    assert mention.needs_human_review is True
    assert not EntityMentionEvent.objects.filter(mention=mention).exists()


@pytest.mark.django_db
def test_bulk_recategorize_forbidden_without_review_rights(client) -> None:
    from apps.meetings.views import _mention_entity_key
    from apps.projects.models import ProjectMemberRole

    analyst = get_user_model().objects.create_user(
        email="bulk-analyst@example.com", password="password"
    )
    project = Project.objects.create(name="Bulk Analyst Scope")
    role = ProjectMemberRole.objects.get(project=project, code="analyst")
    ProjectMembership.objects.create(project=project, user=analyst, role=role)
    mention = _mention()
    mention.meeting.project = project
    mention.meeting.save(update_fields=["project"])
    entity_key = _mention_entity_key(mention)

    client.force_login(analyst)
    response = client.post(
        reverse("analysis:bulk_recategorize_entity", args=[mention.meeting.id]),
        {
            "entity_key": entity_key,
            "category": EntityCategory.SYSTEM,
            "expected_count": "1",
        },
    )
    assert response.status_code == 403
    mention.refresh_from_db()
    assert mention.category == EntityCategory.DOCUMENT


@pytest.mark.django_db
def test_bulk_recategorize_repeat_after_success_is_stale(client) -> None:
    from apps.meetings.views import _mention_entity_key

    user = get_user_model().objects.create_user(
        email="bulk-repeat@example.com", password="password"
    )
    client.force_login(user)
    first = _mention()
    second = _second_mention_same_entity(first, turn_suffix="rep")
    entity_key = _mention_entity_key(first)

    first_resp = client.post(
        reverse("analysis:bulk_recategorize_entity", args=[first.meeting.id]),
        {
            "entity_key": entity_key,
            "category": EntityCategory.SYSTEM,
            "expected_count": "2",
        },
    )
    assert first_resp.status_code == 302

    first.refresh_from_db()
    second.refresh_from_db()
    assert _mention_entity_key(first).startswith(f"{EntityCategory.SYSTEM}:")

    # Old key no longer matches; stale expected_count on new key also blocked.
    old_key_retry = client.post(
        reverse("analysis:bulk_recategorize_entity", args=[first.meeting.id]),
        {
            "entity_key": entity_key,
            "category": EntityCategory.METRIC,
            "expected_count": "2",
        },
    )
    assert old_key_retry.status_code == 302
    first.refresh_from_db()
    second.refresh_from_db()
    assert first.category == EntityCategory.SYSTEM
    assert second.category == EntityCategory.SYSTEM
    assert (
        EntityMentionEvent.objects.filter(
            mention_id__in=[first.id, second.id],
            event_type=EntityMentionEvent.EventType.CHANGED,
            metadata__bulk_action="recategorize",
        ).count()
        == 2
    )