"""UI chrome i18n: language cookie, catalog, and EN/RU smoke."""

from __future__ import annotations

import json
import re

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.urls import reverse
from django.utils import translation

from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntityMention,
)
from apps.core.i18n import js_i18n_catalog
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project, ProjectMembership


User = get_user_model()


def _logged_in(client, email: str):
    user = User.objects.create_user(email=email, password="password")
    client.force_login(user)
    return user


def _meeting_with_speaker(user) -> tuple[Meeting, MeetingSpeaker]:
    project = Project.objects.create(name="i18n Project")
    ProjectMembership.objects.get_or_create(
        project=project,
        user=user,
        defaults={"is_project_manager": True, "display_name": user.email},
    )
    meeting = Meeting.objects.create(
        project=project,
        title="i18n Meeting",
        sample_id="i18n_meeting",
    )
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="Speaker_1")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        source_turn_id="turn_i18n_0000",
        start_s=0.0,
        end_s=1.0,
        text="hello",
    )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Procure",
        category=EntityCategory.DOCUMENT,
    )
    EntityMention.objects.create(
        meeting=meeting,
        meeting_speaker=speaker,
        speaker_turn=turn,
        entity=entity,
        mention_text="procure",
        normalized_text="Procure",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
        context_evidence="hello",
    )
    return meeting, speaker


def _catalog_from_html(html: str) -> dict:
    match = re.search(
        r'<script[^>]*id="att-i18n"[^>]*>(.*?)</script>',
        html,
        flags=re.S,
    )
    assert match, "JS i18n catalog script tag is missing"
    return json.loads(match.group(1))


def _switch_language(client, language: str, next_url: str):
    return client.post(
        reverse("set_language"),
        {"language": language, "next": next_url},
    )


@pytest.mark.django_db
def test_default_language_is_english(client):
    user = _logged_in(client, "i18n-en@example.com")
    response = client.get(reverse("meetings:list"))
    html = response.content.decode()
    assert response.status_code == 200
    assert 'lang="en"' in html
    assert "Workspace" in html
    assert "Meetings" in html
    catalog = _catalog_from_html(html)
    assert catalog["language"].startswith("en")
    assert catalog["details"] == "Details"


@pytest.mark.django_db
def test_language_switch_en_ru_en_sets_cookie_and_redirects(client):
    user = _logged_in(client, "i18n-switch@example.com")
    list_url = reverse("meetings:list")

    to_ru = _switch_language(client, "ru", list_url)
    assert to_ru.status_code == 302
    assert to_ru["Location"] == list_url
    assert to_ru.cookies[settings.LANGUAGE_COOKIE_NAME].value == "ru"

    ru_html = client.get(list_url).content.decode()
    assert 'lang="ru"' in ru_html
    assert "Встречи" in ru_html
    assert "Рабочая область" in ru_html
    ru_catalog = _catalog_from_html(ru_html)
    assert ru_catalog["language"].startswith("ru")
    assert ru_catalog["details"] == "Подробнее"

    to_en = _switch_language(client, "en", list_url)
    assert to_en.status_code == 302
    assert to_en["Location"] == list_url
    assert to_en.cookies[settings.LANGUAGE_COOKIE_NAME].value == "en"
    en_html = client.get(list_url).content.decode()
    assert 'lang="en"' in en_html
    assert "Meetings" in en_html


@pytest.mark.django_db
def test_login_has_language_switcher_and_translated_chrome(client):
    en_html = client.get(reverse("login")).content.decode()
    assert 'data-testid="language-switcher"' in en_html
    assert "Sign in to your account" in en_html
    assert "Sign In" in en_html

    _switch_language(client, "ru", reverse("login"))
    ru_html = client.get(reverse("login")).content.decode()
    assert 'lang="ru"' in ru_html
    assert "Войдите в свой аккаунт" in ru_html
    assert "Войти" in ru_html


@pytest.mark.django_db
def test_js_catalog_payload_has_stable_codes_and_translated_labels():
    with translation.override("en"):
        en = js_i18n_catalog()
    with translation.override("ru"):
        ru = js_i18n_catalog()

    assert en["categories"]["business_process"]["code"] == "PROC"
    assert ru["categories"]["business_process"]["code"] == "PROC"
    assert en["categories"]["business_process"]["display"] == "Business Process"
    assert ru["categories"]["business_process"]["display"] == "Бизнес-процесс"
    assert en["relations"]["proposal"]["code"] == "PROP"
    assert ru["relations"]["proposal"]["code"] == "PROP"
    assert "Proposal" in en["relations"]["proposal"]["label"]
    assert "Предложение" in ru["relations"]["proposal"]["label"]


@pytest.mark.django_db
def test_textchoices_display_labels_follow_active_locale():
    with translation.override("en"):
        assert EntityCategory.BUSINESS_PROCESS.label == "Business Process"
    with translation.override("ru"):
        assert EntityCategory.BUSINESS_PROCESS.label == "Бизнес-процесс"


@pytest.mark.django_db
@pytest.mark.parametrize(
    ("url_name", "en_needle", "ru_needle"),
    [
        ("meetings:list", "Upload Meeting", "Загрузить встречу"),
        ("core:upload_meeting", "Upload Meeting", "Загрузить встречу"),
        ("analysis:pipeline", "NER Pipeline", "Пайплайн NER"),
        ("analysis:review_queue", "Review Queue", "Очередь ревью"),
        ("analysis:entity_dictionary", "Entities", "Сущности"),
        ("projects:analytics_index", "Entity analytics", "Аналитика сущностей"),
    ],
)
def test_key_pages_smoke_en_and_ru(client, url_name, en_needle, ru_needle):
    user = _logged_in(client, f"smoke-{url_name}@example.com")
    url = reverse(url_name)

    en = client.get(url)
    assert en.status_code == 200
    assert en_needle in en.content.decode()

    _switch_language(client, "ru", url)
    ru = client.get(url)
    assert ru.status_code == 200
    html = ru.content.decode()
    assert ru_needle in html
    assert 'lang="ru"' in html




@pytest.mark.django_db
def test_review_queue_filter_panel_follows_locale(client):
    _logged_in(client, "i18n-review-filters@example.com")
    url = reverse("analysis:review_queue")
    _switch_language(client, "ru", url)

    html = client.get(url, {"scope": "all"}).content.decode()
    assert "Все упоминания во всех проектах" in html
    assert "Все проекты" in html
    assert "Все встречи" in html
    assert "Любой статус" in html
    assert "Любая категория" in html
    assert "Макс. уверенность" in html
    assert "Любой пайплайн" in html


@pytest.mark.django_db
def test_meeting_detail_speakers_and_htmx_partials_follow_locale(client):
    user = _logged_in(client, "i18n-detail@example.com")
    meeting, speaker = _meeting_with_speaker(user)
    entity = EntityDictionary.objects.get(project=meeting.project, canonical_name="Procure")

    detail_url = reverse("meetings:detail", args=[meeting.id])
    en = client.get(detail_url)
    assert en.status_code == 200
    assert "Meetings" in en.content.decode()

    _switch_language(client, "ru", detail_url)
    ru_html = client.get(detail_url).content.decode()
    assert "Встречи" in ru_html

    speakers = client.get(reverse("meetings:speakers", args=[meeting.id]))
    assert speakers.status_code == 200
    assert "Идентификация спикеров" in speakers.content.decode() or "Спикеры" in speakers.content.decode()

    quotes = client.get(
        reverse("meetings:speaker_quotes", args=[meeting.id, speaker.id]),
        HTTP_HX_REQUEST="true",
    )
    assert quotes.status_code == 200
    assert "Цитаты" in quotes.content.decode() or speaker.local_label in quotes.content.decode()

    ner_runs = client.get(
        reverse("analysis:meeting_ner_runs", args=[meeting.id]),
        HTTP_HX_REQUEST="true",
    )
    assert ner_runs.status_code == 200

    meeting_context = client.get(
        reverse("analysis:meeting_context_panel", args=[meeting.id]),
        HTTP_HX_REQUEST="true",
    )
    assert meeting_context.status_code == 200

    entity_meetings = client.get(
        reverse("analysis:entity_meetings", args=[entity.id]),
        HTTP_HX_REQUEST="true",
    )
    assert entity_meetings.status_code == 200
    assert meeting.title in entity_meetings.content.decode()

    team = client.get(reverse("projects:team", args=[meeting.project_id]))
    assert team.status_code == 200
    assert "Команда" in team.content.decode() or "команд" in team.content.decode().lower()

    analytics = client.get(reverse("projects:analytics", args=[meeting.project_id]))
    assert analytics.status_code == 200
    assert "Аналитика сущностей" in analytics.content.decode()
    assert "Procure" in analytics.content.decode()
    assert "Контекст встречи" in ru_html


@pytest.mark.django_db
def test_validation_messages_follow_active_locale(client):
    user = _logged_in(client, "i18n-flash@example.com")
    _switch_language(client, "ru", reverse("core:upload_meeting"))
    response = client.post(
        reverse("core:upload_meeting"),
        {"create_project": "1", "name": ""},
    )
    assert response.status_code == 200
    body = response.content.decode()
    assert "This field is required" not in body
    assert "Обязательное поле" in body
