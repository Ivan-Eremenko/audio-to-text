"""Tests for EntitySummary response validation."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

pytest.importorskip("pydantic")
pytestmark = pytest.mark.ml

from apps.analysis.entity_summary_validate import validate_entity_summary_response
from src.contracts.entity_summary import (
    EntitySummaryInputItem,
    EntitySummaryMentionRef,
    EntitySummaryOutputItem,
)


def _request_item(**overrides) -> EntitySummaryInputItem:
    mention_id = overrides.pop("mention_id", uuid4())
    data = {
        "group_id": overrides.pop("group_id", uuid4()),
        "entity_id": overrides.pop("entity_id", uuid4()),
        "canonical_name": "LangGraph",
        "category": "system",
        "meeting_speaker_id": overrides.pop("meeting_speaker_id", uuid4()),
        "speaker_label": "Speaker_1",
        "mentions": [
            EntitySummaryMentionRef(
                mention_id=mention_id,
                mention_text="LangGraph",
                turn_excerpt="We use LangGraph",
            )
        ],
    }
    data.update(overrides)
    return EntitySummaryInputItem.model_validate(data)


def _response_item(request: EntitySummaryInputItem, **overrides) -> EntitySummaryOutputItem:
    data = {
        "group_id": request.group_id,
        "entity_id": request.entity_id,
        "canonical_name": request.canonical_name,
        "category": request.category,
        "meeting_speaker_id": request.meeting_speaker_id,
        "speaker_label": request.speaker_label,
        "summary_text": "Спикер использует LangGraph.",
        "relation_type": "current_state",
        "source_mention_ids": [request.mentions[0].mention_id],
    }
    data.update(overrides)
    return EntitySummaryOutputItem.model_validate(data)


def test_validate_happy_path_fills_empty_source_ids() -> None:
    request = _request_item()
    response = _response_item(request, source_mention_ids=[])
    result = validate_entity_summary_response([request], [response])
    assert result.ok
    assert result.items[0].source_mention_ids == [request.mentions[0].mention_id]


def test_validate_rejects_count_mismatch() -> None:
    request = _request_item()
    result = validate_entity_summary_response([request], [])
    assert not result.ok
    assert any(i.code == "count_mismatch" for i in result.issues)


def test_validate_collapses_duplicate_group_ids() -> None:
    mid_a = uuid4()
    mid_b = uuid4()
    mid_c = uuid4()
    request = _request_item(
        mentions=[
            EntitySummaryMentionRef(mention_id=mid_a, mention_text="SLA", turn_excerpt="a"),
            EntitySummaryMentionRef(mention_id=mid_b, mention_text="СЛА", turn_excerpt="b"),
            EntitySummaryMentionRef(mention_id=mid_c, mention_text="SLA", turn_excerpt="c"),
        ]
    )
    responses = [
        _response_item(
            request,
            summary_text="Интерпретация ранней доставки.",
            relation_type="current_state",
            source_mention_ids=[mid_a, mid_b],
        ),
        _response_item(
            request,
            summary_text="SLA не может быть таким низким.",
            relation_type="proposal",
            source_mention_ids=[mid_c],
        ),
        _response_item(
            request,
            summary_text="Интерпретация ранней доставки.",
            relation_type="proposal",
            source_mention_ids=[mid_a],
        ),
    ]
    result = validate_entity_summary_response([request], responses)
    assert result.ok
    assert len(result.items) == 1
    item = result.items[0]
    assert "Интерпретация ранней доставки." in item.summary_text
    assert "SLA не может быть таким низким." in item.summary_text
    assert item.source_mention_ids == [mid_a, mid_b, mid_c]
    assert item.relation_type == "current_state"


def test_validate_restores_corrupted_entity_id() -> None:
    request = _request_item()
    response = _response_item(request, entity_id=uuid4())
    result = validate_entity_summary_response([request], [response])
    assert result.ok
    assert result.items[0].entity_id == request.entity_id


def test_validate_rejects_invalid_relation_type() -> None:
    request = _request_item()
    crafted = EntitySummaryOutputItem.model_construct(
        group_id=request.group_id,
        entity_id=request.entity_id,
        canonical_name=request.canonical_name,
        category=request.category,
        meeting_speaker_id=request.meeting_speaker_id,
        speaker_label=request.speaker_label,
        summary_text="text",
        relation_type="not_a_type",  # type: ignore[arg-type]
        source_mention_ids=[],
    )
    result = validate_entity_summary_response([request], [crafted])
    assert not result.ok
    assert any(i.code == "invalid_relation_type" for i in result.issues)


def test_validate_falls_back_unknown_mention_ids() -> None:
    request = _request_item()
    response = _response_item(request, source_mention_ids=[uuid4()])
    result = validate_entity_summary_response([request], [response])
    assert result.ok
    assert result.items[0].source_mention_ids == [request.mentions[0].mention_id]


def test_validate_keeps_valid_subset_of_mention_ids() -> None:
    mid_a = uuid4()
    mid_b = uuid4()
    request = _request_item(
        mentions=[
            EntitySummaryMentionRef(mention_id=mid_a, mention_text="A", turn_excerpt="a"),
            EntitySummaryMentionRef(mention_id=mid_b, mention_text="B", turn_excerpt="b"),
        ]
    )
    response = _response_item(request, source_mention_ids=[mid_b, uuid4()])
    result = validate_entity_summary_response([request], [response])
    assert result.ok
    assert result.items[0].source_mention_ids == [mid_b]


def test_validate_remaps_group_id_typo_via_entity_speaker() -> None:
    """Local LLMs often flip one hex digit in UUIDs; recover via triple key."""
    request = _request_item()
    typo_gid = UUID(str(request.group_id)[:-1] + ("0" if str(request.group_id)[-1] != "0" else "1"))
    assert typo_gid != request.group_id
    response = _response_item(request, group_id=typo_gid)
    result = validate_entity_summary_response([request], [response])
    assert result.ok
    assert result.items[0].group_id == request.group_id
    assert result.items[0].entity_id == request.entity_id


def test_validate_rejects_unrecoverable_identity_mismatch() -> None:
    request = _request_item(canonical_name="LangGraph")
    response = _response_item(
        request,
        group_id=uuid4(),
        entity_id=uuid4(),
        meeting_speaker_id=uuid4(),
        canonical_name="SomethingElse",
    )
    result = validate_entity_summary_response([request], [response])
    assert not result.ok
    codes = {i.code for i in result.issues}
    assert "missing_group_id" in codes
    assert "extra_group_id" in codes


def test_schema_requires_items() -> None:
    from src.contracts.entity_summary import entity_summary_batch_json_schema

    payload = entity_summary_batch_json_schema()
    assert payload["name"] == "entity_summary_batch"
    assert payload["schema"]["required"] == ["items"]
