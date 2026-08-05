"""Unit tests for Perplexity entity-normalize Pydantic contracts."""

from __future__ import annotations

from uuid import uuid4

import pytest

pytest.importorskip("pydantic")
pytestmark = pytest.mark.ml

from pydantic import ValidationError

from src.contracts.perplexity_normalize import (
    QUOTE_MAX_LENGTH,
    EntityNormalizeBatch,
    EntityNormalizeEnvelope,
    EntityNormalizeItem,
    compute_name_corrected,
    entity_normalize_batch_json_schema,
    names_equal,
    seed_normalize_item,
)


def test_seed_normalize_item_neutral_and_strips() -> None:
    entity_id = uuid4()
    item = seed_normalize_item(
        id=entity_id,
        canonical_name="  LangGraph  ",
        category="system",
        quote="  we use LangGraph for agents  ",
    )
    assert item.id == entity_id
    assert item.canonical_name == "LangGraph"
    assert item.perplexity_normalize_entity == "LangGraph"
    assert item.name_corrected is False
    assert item.quote == "we use LangGraph for agents"
    assert item.flag_matches_names() is True


def test_empty_canonical_name_rejected() -> None:
    with pytest.raises(ValidationError):
        EntityNormalizeItem(
            id=uuid4(),
            canonical_name="   ",
            category="system",
            quote="",
            perplexity_normalize_entity="LangGraph",
            name_corrected=True,
        )


def test_empty_perplexity_normalize_entity_rejected() -> None:
    with pytest.raises(ValidationError):
        EntityNormalizeItem(
            id=uuid4(),
            canonical_name="LangGraph",
            category="system",
            quote="",
            perplexity_normalize_entity="",
            name_corrected=False,
        )


def test_quote_max_length() -> None:
    entity_id = uuid4()
    ok_quote = "x" * QUOTE_MAX_LENGTH
    item = EntityNormalizeItem(
        id=entity_id,
        canonical_name="Doc",
        category="document",
        quote=ok_quote,
        perplexity_normalize_entity="Doc",
        name_corrected=False,
    )
    assert len(item.quote) == QUOTE_MAX_LENGTH

    with pytest.raises(ValidationError):
        EntityNormalizeItem(
            id=entity_id,
            canonical_name="Doc",
            category="document",
            quote="x" * (QUOTE_MAX_LENGTH + 1),
            perplexity_normalize_entity="Doc",
            name_corrected=False,
        )


def test_invalid_category_rejected() -> None:
    with pytest.raises(ValidationError):
        EntityNormalizeItem(
            id=uuid4(),
            canonical_name="X",
            category="not_a_category",  # type: ignore[arg-type]
            quote="",
            perplexity_normalize_entity="X",
            name_corrected=False,
        )


def test_names_equal_and_compute_name_corrected() -> None:
    assert names_equal(" LangGraph ", "LangGraph") is True
    assert names_equal("LangGraph", "langgraph") is False
    assert compute_name_corrected("LangGraph", "LangGraph") is False
    assert compute_name_corrected("LankGraph", "LangGraph") is True
    assert compute_name_corrected("LangGraph", "langgraph") is True


def test_flag_matches_names() -> None:
    matching = EntityNormalizeItem(
        id=uuid4(),
        canonical_name="LankGraph",
        category="system",
        quote="",
        perplexity_normalize_entity="LangGraph",
        name_corrected=True,
    )
    assert matching.flag_matches_names() is True

    mismatched = EntityNormalizeItem(
        id=uuid4(),
        canonical_name="LankGraph",
        category="system",
        quote="",
        perplexity_normalize_entity="LangGraph",
        name_corrected=False,
    )
    assert mismatched.flag_matches_names() is False


def test_entity_normalize_batch_json_schema_shape() -> None:
    payload = entity_normalize_batch_json_schema()
    assert payload["name"] == "entity_normalize_batch"
    schema = payload["schema"]
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["entities"]
    assert "entities" in schema["properties"]

    defs = schema.get("$defs") or schema.get("definitions") or {}
    item_def = defs.get("EntityNormalizeItem")
    assert item_def is not None
    assert item_def["additionalProperties"] is False
    assert set(item_def["required"]) == {
        "id",
        "canonical_name",
        "category",
        "quote",
        "perplexity_normalize_entity",
        "name_corrected",
    }
    category_schema = item_def["properties"]["category"]
    # Pydantic may put enum on the property or under anyOf
    enum_values = category_schema.get("enum")
    if enum_values is None and "anyOf" in category_schema:
        enum_values = next(
            (branch.get("enum") for branch in category_schema["anyOf"] if "enum" in branch),
            None,
        )
    assert enum_values is not None
    assert "system" in enum_values
    assert "document" in enum_values


def test_batch_json_round_trip() -> None:
    a = seed_normalize_item(
        id=uuid4(),
        canonical_name="LankGraph",
        category="system",
        quote="ASR said LankGraph",
    )
    b = seed_normalize_item(
        id=uuid4(),
        canonical_name="Bitrix",
        category="system",
        quote="",
    )
    batch = EntityNormalizeBatch(entities=[a, b])
    dumped = batch.model_dump(mode="json")
    restored = EntityNormalizeBatch.model_validate(dumped)
    assert restored == batch
    assert isinstance(dumped["entities"][0]["id"], str)


def test_envelope_keeps_meeting_id_batch_serializes_separately() -> None:
    meeting_id = uuid4()
    project_id = uuid4()
    item = seed_normalize_item(
        id=uuid4(),
        canonical_name="CRM",
        category="system",
    )
    envelope = EntityNormalizeEnvelope(
        meeting_id=meeting_id,
        project_id=project_id,
        batch=EntityNormalizeBatch(entities=[item]),
    )
    assert envelope.meeting_id == meeting_id
    assert envelope.project_id == project_id

    envelope_dump = envelope.model_dump(mode="json")
    assert envelope_dump["meeting_id"] == str(meeting_id)
    assert "meeting_id" not in envelope.batch.model_dump(mode="json")
    assert set(envelope.batch.model_dump(mode="json").keys()) == {"entities"}
