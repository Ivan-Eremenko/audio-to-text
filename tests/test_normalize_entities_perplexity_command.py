"""Tests for normalize_entities_perplexity management command."""

from __future__ import annotations

import json
from io import StringIO

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.analysis.models import EntityCategory, EntityDictionary, EntityMention
from apps.meetings.models import Meeting
from apps.projects.models import Project
from src.llm.providers.base import CompletionResult


class _FakeProvider:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def complete_chat(self, **kwargs) -> CompletionResult:
        content = self._responses[self.calls]
        self.calls += 1
        return CompletionResult(content=content, model="fake", latency_sec=0.01)


def _meeting_with_entity():
    project = Project.objects.create(name="Cmd Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Cmd Meeting",
        sample_id="cmd_meeting",
    )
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
    return meeting, entity


def _response(entity: EntityDictionary) -> str:
    return json.dumps(
        {
            "entities": [
                {
                    "id": str(entity.id),
                    "canonical_name": entity.canonical_name,
                    "category": entity.category,
                    "quote": "LankGraph",
                    "perplexity_normalize_entity": "LangGraph",
                    "name_corrected": True,
                }
            ]
        }
    )


@pytest.mark.django_db
def test_command_dry_run_default(monkeypatch: pytest.MonkeyPatch) -> None:
    meeting, entity = _meeting_with_entity()
    provider = _FakeProvider([_response(entity)])
    monkeypatch.setattr(
        "apps.analysis.management.commands.normalize_entities_perplexity.cursor_cli_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "apps.analysis.entity_normalize_pipeline.normalize_entity_batch",
        lambda batch, **kwargs: (
            __import__("src.contracts.perplexity_normalize", fromlist=["EntityNormalizeBatch"])
            .EntityNormalizeBatch.model_validate(json.loads(_response(entity))),
            [],
        ),
    )
    out = StringIO()
    call_command("normalize_entities_perplexity", "--meeting", str(meeting.id), stdout=out)
    entity.refresh_from_db()
    assert entity.canonical_name == "LankGraph"
    assert "dry-run" in out.getvalue()
    assert provider.calls == 0  # patched at batch level


@pytest.mark.django_db
def test_command_apply_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    meeting, entity = _meeting_with_entity()

    def _fake_batch(batch, **kwargs):
        from src.contracts.perplexity_normalize import EntityNormalizeBatch

        return EntityNormalizeBatch.model_validate(json.loads(_response(entity))), []

    monkeypatch.setattr(
        "apps.analysis.management.commands.normalize_entities_perplexity.cursor_cli_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "apps.analysis.entity_normalize_pipeline.normalize_entity_batch",
        _fake_batch,
    )
    out = StringIO()
    call_command(
        "normalize_entities_perplexity",
        "--meeting",
        str(meeting.id),
        "--apply",
        stdout=out,
    )
    entity.refresh_from_db()
    assert entity.canonical_name == "LangGraph"
    assert "renamed=1" in out.getvalue()


@pytest.mark.django_db
def test_command_failure_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    meeting, entity = _meeting_with_entity()

    def _boom(batch, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr(
        "apps.analysis.management.commands.normalize_entities_perplexity.cursor_cli_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "apps.analysis.entity_normalize_pipeline.normalize_entity_batch",
        _boom,
    )
    with pytest.raises(CommandError, match="boom"):
        call_command(
            "normalize_entities_perplexity",
            "--meeting",
            str(meeting.id),
            "--apply",
        )
    entity.refresh_from_db()
    assert entity.canonical_name == "LankGraph"
