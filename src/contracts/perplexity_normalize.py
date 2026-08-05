"""Pydantic contracts for Perplexity entity-name normalization (request + response)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from src.contracts.entities import EntityCategory

QUOTE_MAX_LENGTH = 400

_ITEM_REQUIRED_FIELDS = (
    "id",
    "canonical_name",
    "category",
    "quote",
    "perplexity_normalize_entity",
    "name_corrected",
)


def names_equal(a: str, b: str) -> bool:
    """Case-sensitive equality after strip (register is significant)."""
    return a.strip() == b.strip()


def compute_name_corrected(canonical: str, normalized: str) -> bool:
    """True iff normalized spelling differs from canonical under names_equal."""
    return not names_equal(canonical, normalized)


def seed_normalize_item(
    *,
    id: UUID,
    canonical_name: str,
    category: EntityCategory,
    quote: str = "",
) -> EntityNormalizeItem:
    """Build a neutral request item (normalize == canonical, flag False)."""
    name = canonical_name.strip()
    return EntityNormalizeItem(
        id=id,
        canonical_name=name,
        category=category,
        quote=quote.strip()[:QUOTE_MAX_LENGTH],
        perplexity_normalize_entity=name,
        name_corrected=False,
    )


class EntityNormalizeItem(BaseModel):
    """Single dictionary entity for normalize request/response."""

    id: UUID
    canonical_name: str
    category: EntityCategory
    quote: str = Field(default="", max_length=QUOTE_MAX_LENGTH)
    perplexity_normalize_entity: str
    name_corrected: bool

    @field_validator("canonical_name", "perplexity_normalize_entity")
    @classmethod
    def _non_empty_stripped_name(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be non-empty")
        return stripped

    @field_validator("quote")
    @classmethod
    def _strip_quote(cls, value: str) -> str:
        return value.strip()

    def flag_matches_names(self) -> bool:
        """Whether name_corrected matches compute_name_corrected for this item."""
        return self.name_corrected == compute_name_corrected(
            self.canonical_name,
            self.perplexity_normalize_entity,
        )


class EntityNormalizeBatch(BaseModel):
    """Perplexity structured-output schema: entities only (no pipeline metadata)."""

    entities: list[EntityNormalizeItem] = Field(min_length=1)


class EntityNormalizeEnvelope(BaseModel):
    """Local export/CLI wrapper; not sent as Perplexity SO root."""

    meeting_id: UUID
    project_id: UUID | None = None
    batch: EntityNormalizeBatch


def _force_additional_properties_false(node: Any) -> None:
    """Recursively set additionalProperties: false on JSON-schema objects."""
    if not isinstance(node, dict):
        return
    if node.get("type") == "object" or "properties" in node:
        node["additionalProperties"] = False
    for key, value in list(node.items()):
        if key in {"properties", "$defs", "definitions"} and isinstance(value, dict):
            for child in value.values():
                _force_additional_properties_false(child)
        elif key == "items":
            _force_additional_properties_false(value)
        elif key == "anyOf" and isinstance(value, list):
            for child in value:
                _force_additional_properties_false(child)


def entity_normalize_batch_json_schema() -> dict[str, Any]:
    """Strict JSON schema payload for Perplexity response_format.json_schema."""
    schema = EntityNormalizeBatch.model_json_schema()
    _force_additional_properties_false(schema)

    # Ensure item required set is complete when $ref is inlined or in $defs.
    defs = schema.get("$defs") or schema.get("definitions") or {}
    item_def = defs.get("EntityNormalizeItem")
    if isinstance(item_def, dict):
        item_def["required"] = list(_ITEM_REQUIRED_FIELDS)
        item_def["additionalProperties"] = False

    schema["required"] = ["entities"]
    schema["additionalProperties"] = False

    return {
        "name": "entity_normalize_batch",
        "schema": schema,
    }
