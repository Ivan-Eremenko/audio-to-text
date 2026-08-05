"""Tests for Perplexity normalize response validation."""

from __future__ import annotations

from uuid import uuid4

import pytest

pytest.importorskip("pydantic")
pytestmark = pytest.mark.ml

from src.contracts.perplexity_normalize import (
    EntityNormalizeBatch,
    EntityNormalizeItem,
    seed_normalize_item,
)
from apps.analysis.entity_normalize_validate import validate_normalize_response


def _item(**overrides) -> EntityNormalizeItem:
    base = seed_normalize_item(
        id=overrides.pop("id", uuid4()),
        canonical_name=overrides.pop("canonical_name", "LankGraph"),
        category=overrides.pop("category", "system"),
        quote=overrides.pop("quote", "quote"),
    )
    data = base.model_dump()
    data.update(overrides)
    return EntityNormalizeItem.model_validate(data)


def test_validate_happy_path() -> None:
    entity_id = uuid4()
    request = EntityNormalizeBatch(
        entities=[_item(id=entity_id, canonical_name="LankGraph")]
    )
    response = EntityNormalizeBatch(
        entities=[
            _item(
                id=entity_id,
                canonical_name="LankGraph",
                perplexity_normalize_entity="LangGraph",
                name_corrected=True,
            )
        ]
    )
    result = validate_normalize_response(request, response)
    assert result.ok
    assert len(result.corrected_items) == 1


def test_validate_rejects_swapped_canonical() -> None:
    a, b = uuid4(), uuid4()
    request = EntityNormalizeBatch(
        entities=[
            _item(id=a, canonical_name="Alpha"),
            _item(id=b, canonical_name="Beta"),
        ]
    )
    response = EntityNormalizeBatch(
        entities=[
            _item(id=a, canonical_name="Beta", perplexity_normalize_entity="Beta", name_corrected=False),
            _item(id=b, canonical_name="Alpha", perplexity_normalize_entity="Alpha", name_corrected=False),
        ]
    )
    result = validate_normalize_response(request, response)
    assert not result.ok
    assert any(issue.code == "canonical_name_mismatch" for issue in result.issues)


def test_validate_rejects_missing_id() -> None:
    request = EntityNormalizeBatch(entities=[_item()])
    response = EntityNormalizeBatch(
        entities=[
            _item(
                id=uuid4(),
                perplexity_normalize_entity="X",
                name_corrected=True,
            )
        ]
    )
    result = validate_normalize_response(request, response)
    assert not result.ok
    codes = {issue.code for issue in result.issues}
    assert "missing_id" in codes or "extra_id" in codes


def test_validate_rejects_flag_mismatch() -> None:
    entity_id = uuid4()
    request = EntityNormalizeBatch(entities=[_item(id=entity_id)])
    response = EntityNormalizeBatch(
        entities=[
            _item(
                id=entity_id,
                perplexity_normalize_entity="LangGraph",
                name_corrected=False,
            )
        ]
    )
    result = validate_normalize_response(request, response)
    assert not result.ok
    assert any(issue.code == "flag_mismatch" for issue in result.issues)


def test_validate_rejects_category_change() -> None:
    entity_id = uuid4()
    request = EntityNormalizeBatch(
        entities=[_item(id=entity_id, category="system")]
    )
    response = EntityNormalizeBatch(
        entities=[
            _item(
                id=entity_id,
                category="document",
                perplexity_normalize_entity="LankGraph",
                name_corrected=False,
            )
        ]
    )
    result = validate_normalize_response(request, response)
    assert not result.ok
    assert any(issue.code == "category_mismatch" for issue in result.issues)
