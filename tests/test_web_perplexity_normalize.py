"""UI tests for Cursor CLI entity normalize button and endpoint."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from django.contrib.auth import get_user_model
from django.contrib.messages import get_messages
from django.urls import reverse

from apps.analysis.entity_normalize_apply import ApplyChange, ApplyNormalizeResult
from apps.analysis.entity_normalize_pipeline import MeetingNormalizeRunResult
from apps.analysis.models import EntityCategory, EntityDictionary, EntityMention
from apps.analysis.services import get_or_create_analysis_state
from apps.meetings.models import Meeting
from apps.projects.models import Project, ProjectMembership
from src.contracts.perplexity_normalize import EntityNormalizeItem


def _setup(client, *, with_entity: bool = True):
    user = get_user_model().objects.create_user(
        email="pplx@example.com",
        password="password",
    )
    client.force_login(user)
    project = Project.objects.create(name="Pplx UI Project")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        is_project_manager=True,
        display_name=user.email,
    )
    meeting = Meeting.objects.create(
        project=project,
        title="Pplx UI Meeting",
        sample_id="pplx_ui_meeting",
    )
    entity = None
    if with_entity:
        entity = EntityDictionary.objects.create(
            project=project,
            canonical_name="LankGraph",
            category=EntityCategory.SYSTEM,
        )
        EntityMention.objects.create(
            meeting=meeting,
            entity=entity,
            mention_text="LankGraph",
            normalized_text="LankGraph",
            category=EntityCategory.SYSTEM,
            pipeline_version="t",
        )
    return user, meeting, entity


@pytest.mark.django_db
def test_detail_shows_normalize_button_by_testid(client, monkeypatch) -> None:
    _user, meeting, _entity = _setup(client)
    monkeypatch.setattr("apps.meetings.views.cursor_cli_available", lambda: True)
    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    body = response.content.decode()
    assert 'data-testid="perplexity-normalize-btn"' in body
    assert "ent-normalize-btn" in body
    assert "Normalize entity names with Cursor" in body


@pytest.mark.django_db
def test_detail_hides_button_without_cli(client, monkeypatch) -> None:
    _user, meeting, _entity = _setup(client)
    monkeypatch.setattr("apps.meetings.views.cursor_cli_available", lambda: False)
    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    assert 'data-testid="perplexity-normalize-btn"' not in response.content.decode()


@pytest.mark.django_db
def test_normalize_post_success_flash(client, monkeypatch) -> None:
    _user, meeting, entity = _setup(client)
    monkeypatch.setattr("apps.meetings.views.cursor_cli_available", lambda: True)

    item = EntityNormalizeItem(
        id=entity.id,
        canonical_name="LankGraph",
        category=EntityCategory.SYSTEM,
        quote="LankGraph",
        perplexity_normalize_entity="LangGraph",
        name_corrected=True,
    )
    fake = MeetingNormalizeRunResult(
        ok=True,
        dry_run=False,
        entity_count=1,
        chunk_count=1,
        apply=ApplyNormalizeResult(
            renamed=1,
            merged=0,
            dry_run=False,
            changes=[
                ApplyChange(
                    action="rename",
                    source_id=str(entity.id),
                    target_id=str(entity.id),
                    old_name="LankGraph",
                    new_name="LangGraph",
                )
            ],
        ),
        response_items=[item],
    )
    with patch(
        "apps.meetings.views.run_meeting_entity_normalize",
        return_value=fake,
    ) as mocked:
        response = client.post(
            reverse("meetings:normalize_entities_perplexity", args=[meeting.id]),
            follow=True,
        )
    assert response.status_code == 200
    mocked.assert_called_once()
    assert mocked.call_args.kwargs.get("apply") is True
    texts = [str(m) for m in get_messages(response.wsgi_request)]
    assert any("1 names updated" in text for text in texts)
    seed = response.context["inbox_flash_seed"]
    assert seed
    assert seed[0]["detail"]["renamed"] == 1
    assert seed[0]["detail"]["items"][0]["action"] == "rename"
    assert seed[0]["detail"]["items"][0]["old_name"] == "LankGraph"
    entity.refresh_from_db()
    assert entity.canonical_name == "LankGraph"


@pytest.mark.django_db
def test_detail_shows_last_normalize_report(client, monkeypatch) -> None:
    _user, meeting, entity = _setup(client)
    monkeypatch.setattr("apps.meetings.views.cursor_cli_available", lambda: True)
    state = get_or_create_analysis_state(meeting)
    state.metadata = {
        "perplexity_normalize": {
            "status": "ok",
            "entity_count": 1,
            "ui_report": {
                "ran_at": "2026-07-29T00:00:00+00:00",
                "entity_count": 1,
                "renamed": 1,
                "merged": 0,
                "unchanged": 0,
                "items": [
                    {
                        "id": str(entity.id),
                        "category": "system",
                        "action": "rename",
                        "old_name": "LankGraph",
                        "new_name": "LangGraph",
                    }
                ],
            },
        }
    }
    state.save(update_fields=["metadata", "updated_at"])

    response = client.get(reverse("meetings:detail", args=[meeting.id]))
    assert response.status_code == 200
    body = response.content.decode()
    assert 'data-testid="normalize-report-btn"' in body
    assert 'id="entity-normalize-report"' in body
    assert "LankGraph" in body


@pytest.mark.django_db
def test_normalize_post_reject_no_db_write(client, monkeypatch) -> None:
    _user, meeting, entity = _setup(client)
    monkeypatch.setattr("apps.meetings.views.cursor_cli_available", lambda: True)

    fake = MeetingNormalizeRunResult(
        ok=False,
        dry_run=False,
        entity_count=1,
        chunk_count=1,
        error="chunk 0: validation failed",
        issues=["flag_mismatch: bad"],
    )
    with patch(
        "apps.meetings.views.run_meeting_entity_normalize",
        return_value=fake,
    ):
        response = client.post(
            reverse("meetings:normalize_entities_perplexity", args=[meeting.id]),
            follow=True,
        )
    texts = [str(m) for m in get_messages(response.wsgi_request)]
    assert any("rejected" in text.lower() for text in texts)
    entity.refresh_from_db()
    assert entity.canonical_name == "LankGraph"


@pytest.mark.django_db
def test_normalize_post_missing_cli_flash(client, monkeypatch) -> None:
    _user, meeting, _entity = _setup(client)
    monkeypatch.setattr("apps.meetings.views.cursor_cli_available", lambda: False)
    response = client.post(
        reverse("meetings:normalize_entities_perplexity", args=[meeting.id]),
        follow=True,
    )
    texts = [str(m) for m in get_messages(response.wsgi_request)]
    assert any("Cursor Agent CLI not found" in text for text in texts)


@pytest.mark.django_db
def test_normalize_post_requires_edit_permission(client, monkeypatch) -> None:
    user = get_user_model().objects.create_user(
        email="viewer@example.com",
        password="password",
    )
    client.force_login(user)
    project = Project.objects.create(name="Viewer Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Locked",
        sample_id="locked_meeting",
    )
    monkeypatch.setattr("apps.meetings.views.cursor_cli_available", lambda: True)
    response = client.post(
        reverse("meetings:normalize_entities_perplexity", args=[meeting.id]),
    )
    assert response.status_code in {403, 404}
