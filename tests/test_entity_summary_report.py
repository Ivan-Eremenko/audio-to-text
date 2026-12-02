"""Tests for EntitySummary UI report builder."""

from __future__ import annotations

from uuid import uuid4

import pytest

from apps.analysis.entity_summary_apply import ApplyEntitySummaryResult
from apps.analysis.entity_summary_report import (
    REPORT_KIND,
    build_entity_summary_ui_report,
    live_entity_summary_report_items,
    ui_report_from_audit,
    with_live_entity_summary_items,
)
from apps.analysis.models import EntityCategory, EntityDictionary, EntitySummary
from apps.meetings.models import Meeting
from apps.projects.models import Project
from src.contracts.entity_summary import EntitySummaryOutputItem


def _item(**overrides) -> EntitySummaryOutputItem:
    payload = {
        "group_id": uuid4(),
        "entity_id": uuid4(),
        "canonical_name": "LangGraph",
        "category": EntityCategory.SYSTEM,
        "meeting_speaker_id": uuid4(),
        "speaker_label": "Speaker_1",
        "summary_text": "Спикер использует LangGraph.",
        "relation_type": "current_state",
        "source_mention_ids": [uuid4()],
    }
    payload.update(overrides)
    return EntitySummaryOutputItem.model_validate(payload)


def test_build_entity_summary_ui_report() -> None:
    item = _item()
    report = build_entity_summary_ui_report(
        response_items=[item],
        apply=ApplyEntitySummaryResult(created=1, dry_run=False),
        triple_count=1,
        model_id="fake-model",
    )
    assert report["kind"] == REPORT_KIND
    assert report["created"] == 1
    assert report["triple_count"] == 1
    assert report["model_id"] == "fake-model"
    assert len(report["items"]) == 1
    assert report["items"][0]["entity_name"] == "LangGraph"
    assert report["items"][0]["speaker_label"] == "Speaker_1"
    assert report["items"][0]["category"] == EntityCategory.SYSTEM
    assert report["items"][0]["relation_type"] == "current_state"


def test_ui_report_from_audit_prefers_stored_with_category() -> None:
    stored = {
        "kind": REPORT_KIND,
        "created": 2,
        "triple_count": 2,
        "model_id": "m",
        "items": [
            {
                "entity_name": "A",
                "speaker_label": "S",
                "category": EntityCategory.SYSTEM,
                "relation_type": "proposal",
                "summary_text": "x",
            }
        ],
    }
    assert ui_report_from_audit({"status": "ok", "ui_report": stored}) == stored


def test_ui_report_from_audit_rebuilds_when_stored_missing_category() -> None:
    item = _item(category=EntityCategory.METRIC)
    stored = {
        "kind": REPORT_KIND,
        "created": 1,
        "triple_count": 1,
        "model_id": "old",
        "items": [
            {
                "entity_name": "LangGraph",
                "speaker_label": "Speaker_1",
                "relation_type": "current_state",
                "summary_text": "old",
            }
        ],
    }
    audit = {
        "status": "ok",
        "triple_count": 1,
        "model_id": "fake",
        "ui_report": stored,
        "apply": {"created": 1, "dry_run": False, "group_ids": [str(item.group_id)]},
        "response_chunks": [{"items": [item.model_dump(mode="json")]}],
    }
    report = ui_report_from_audit(audit)
    assert report is not None
    assert report["items"][0]["category"] == EntityCategory.METRIC
    assert report["model_id"] == "fake"


def test_ui_report_from_audit_rebuilds() -> None:
    item = _item()
    audit = {
        "status": "ok",
        "triple_count": 1,
        "model_id": "fake",
        "ran_at": "2026-01-01T00:00:00+00:00",
        "apply": {"created": 1, "dry_run": False, "group_ids": [str(item.group_id)]},
        "response_chunks": [{"items": [item.model_dump(mode="json")]}],
    }
    report = ui_report_from_audit(audit)
    assert report is not None
    assert report["created"] == 1
    assert report["items"][0]["entity_name"] == "LangGraph"


def test_ui_report_from_audit_rejects_failed() -> None:
    assert ui_report_from_audit({"status": "failed", "ui_report": {"items": []}}) is None


@pytest.mark.django_db
def test_with_live_entity_summary_items_adds_summary_id() -> None:
    project = Project.objects.create(name="Report Live")
    meeting = Meeting.objects.create(
        project=project,
        title="Report Live Meeting",
        sample_id="report_live",
    )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="1C",
        category=EntityCategory.SYSTEM,
    )
    row = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text="1C is used for inventory.",
        relation_type="current_state",
    )
    report = {
        "kind": REPORT_KIND,
        "created": 1,
        "triple_count": 1,
        "model_id": "fake",
        "items": [
            {
                "entity_name": "stale",
                "speaker_label": "stale",
                "category": EntityCategory.SYSTEM,
                "relation_type": "proposal",
                "summary_text": "stale",
            }
        ],
    }
    synced = with_live_entity_summary_items(meeting, report)
    assert synced is not None
    assert synced["created"] == 1
    assert len(synced["items"]) == 1
    assert synced["items"][0]["summary_id"] == str(row.id)
    assert synced["items"][0]["entity_id"] == str(entity.id)
    assert synced["items"][0]["entity_name"] == "1C"
    assert synced["items"][0]["relation_type"] == "current_state"
    assert live_entity_summary_report_items(meeting)[0]["summary_id"] == str(row.id)


@pytest.mark.django_db
def test_with_live_entity_summary_items_builds_report_without_audit() -> None:
    project = Project.objects.create(name="Report Live Bare")
    meeting = Meeting.objects.create(
        project=project,
        title="Report Live Bare Meeting",
        sample_id="report_live_bare",
    )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="1C",
        category=EntityCategory.SYSTEM,
    )
    long_text = ("1C is used for inventory across warehouses and stores. " * 8).strip()
    row = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text=long_text,
        relation_type="current_state",
    )
    synced = with_live_entity_summary_items(meeting, None)
    assert synced is not None
    assert synced["kind"] == REPORT_KIND
    assert synced["created"] == 1
    assert len(synced["items"]) == 1
    assert synced["items"][0]["summary_id"] == str(row.id)
    assert synced["items"][0]["entity_id"] == str(entity.id)
    assert synced["items"][0]["summary_text"] == long_text
    assert len(synced["items"][0]["summary_text"]) > 180


@pytest.mark.django_db
def test_build_entity_summary_json_export_includes_full_text() -> None:
    from apps.analysis.entity_summary_report import build_entity_summary_json_export
    from apps.analysis.services import get_or_create_analysis_state

    project = Project.objects.create(name="Export JSON Project")
    meeting = Meeting.objects.create(
        project=project,
        title="Export JSON Meeting",
        sample_id="export_json",
    )
    entity = EntityDictionary.objects.create(
        project=project,
        canonical_name="Latency",
        category=EntityCategory.METRIC,
    )
    long_text = "Latency is high. " * 20
    row = EntitySummary.objects.create(
        meeting=meeting,
        entity=entity,
        summary_text=long_text,
        relation_type="problem",
        source_refs=[{"mention_id": str(uuid4())}],
    )
    state = get_or_create_analysis_state(meeting)
    state.metadata = {
        **(state.metadata or {}),
        "entity_summary": {
            "status": "ok",
            "model_id": "qwen-test",
            "ran_at": "2026-07-29T12:00:00+00:00",
        },
    }
    state.save(update_fields=["metadata", "updated_at"])

    payload = build_entity_summary_json_export(meeting)
    assert payload["kind"] == REPORT_KIND
    assert payload["meeting_id"] == str(meeting.id)
    assert payload["sample_id"] == "export_json"
    assert payload["model_id"] == "qwen-test"
    assert payload["triple_count"] == 1
    assert len(payload["items"]) == 1
    item = payload["items"][0]
    assert item["summary_id"] == str(row.id)
    assert item["entity_id"] == str(entity.id)
    assert item["entity_name"] == "Latency"
    assert item["category"] == EntityCategory.METRIC
    assert item["relation_type"] == "problem"
    assert item["summary_text"] == long_text
    assert item["source_refs"] == [{"mention_id": str(row.source_refs[0]["mention_id"])}]


def test_build_entity_summary_ui_report_includes_duration() -> None:
    item = _item()
    report = build_entity_summary_ui_report(
        response_items=[item],
        apply=ApplyEntitySummaryResult(created=1, dry_run=False),
        triple_count=1,
        model_id="fake-model",
        duration_sec=42.5,
    )
    assert report["duration_sec"] == 42.5
    assert report["duration_label"] == "42.5s"


def test_ui_report_from_audit_includes_duration() -> None:
    item = _item()
    audit = {
        "status": "ok",
        "triple_count": 1,
        "model_id": "fake",
        "ran_at": "2026-01-01T00:00:00+00:00",
        "duration_sec": 125.0,
        "apply": {"created": 1, "dry_run": False, "group_ids": [str(item.group_id)]},
        "response_chunks": [{"items": [item.model_dump(mode="json")]}],
    }
    report = ui_report_from_audit(audit)
    assert report is not None
    assert report["duration_sec"] == 125.0
    assert report["duration_label"] == "2m 05s"
