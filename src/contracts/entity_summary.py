"""Pydantic contracts for EntitySummary LLM generation (request + response)."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID, uuid5, NAMESPACE_URL

from pydantic import BaseModel, Field, field_validator

from src.contracts.entities import EntityCategory

EXCERPT_MAX_LENGTH = 600

RelationType = Literal[
    "requirement",
    "current_state",
    "proposal",
    "problem",
    "decision",
    "evidence",
]

RELATION_TYPES: frozenset[str] = frozenset(
    {
        "requirement",
        "current_state",
        "proposal",
        "problem",
        "decision",
        "evidence",
    }
)

_OUTPUT_ITEM_REQUIRED_FIELDS = (
    "group_id",
    "entity_id",
    "canonical_name",
    "category",
    "meeting_speaker_id",
    "speaker_label",
    "summary_text",
    "relation_type",
    "source_mention_ids",
)


def make_group_id(
    meeting_id: UUID,
    entity_id: UUID,
    meeting_speaker_id: UUID | None,
) -> UUID:
    """Stable id for a (meeting, entity, speaker) triple."""
    speaker_key = str(meeting_speaker_id) if meeting_speaker_id else "none"
    return uuid5(NAMESPACE_URL, f"entity-summary:{meeting_id}:{entity_id}:{speaker_key}")


class EntitySummaryContextTurn(BaseModel):
    """Neighbor SpeakerTurn in the conversational window around a mention."""

    turn_id: UUID
    source_turn_id: str = ""
    speaker_label: str = "Unknown speaker"
    text: str = Field(default="", max_length=EXCERPT_MAX_LENGTH)
    start_s: float | None = None

    @field_validator("source_turn_id", "speaker_label", "text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip()


class EntitySummaryMentionRef(BaseModel):
    """One mention included in a summary triple export."""

    mention_id: UUID
    mention_text: str = ""
    turn_excerpt: str = Field(default="", max_length=EXCERPT_MAX_LENGTH)
    turn_id: UUID | None = None
    source_turn_id: str = ""
    start_s: float | None = None
    preceding_turns: list[EntitySummaryContextTurn] = Field(default_factory=list)
    following_turns: list[EntitySummaryContextTurn] = Field(default_factory=list)

    @field_validator("mention_text", "turn_excerpt", "source_turn_id")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        return value.strip()


class EntitySummaryInputItem(BaseModel):
    """Triple + mention context sent to the LLM."""

    group_id: UUID
    entity_id: UUID
    canonical_name: str
    category: EntityCategory
    meeting_speaker_id: UUID | None = None
    speaker_label: str = "Unknown speaker"
    mentions: list[EntitySummaryMentionRef] = Field(min_length=1)

    @field_validator("canonical_name", "speaker_label")
    @classmethod
    def _non_empty_stripped(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be non-empty")
        return stripped


class EntitySummaryOutputItem(BaseModel):
    """LLM response row for one triple."""

    group_id: UUID
    entity_id: UUID
    canonical_name: str
    category: EntityCategory
    meeting_speaker_id: UUID | None = None
    speaker_label: str = "Unknown speaker"
    summary_text: str
    relation_type: RelationType
    source_mention_ids: list[UUID] = Field(default_factory=list)

    @field_validator("canonical_name", "speaker_label", "summary_text")
    @classmethod
    def _non_empty_stripped(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be non-empty")
        return stripped


class EntitySummaryBatch(BaseModel):
    """Structured-output schema root: items only (no pipeline metadata)."""

    items: list[EntitySummaryOutputItem] = Field(min_length=1)


class EntitySummaryEnvelope(BaseModel):
    """Local export/CLI wrapper; not sent as SO root."""

    meeting_id: UUID
    project_id: UUID | None = None
    items: list[EntitySummaryInputItem]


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


def entity_summary_batch_json_schema(
    *, expected_items: int | None = None
) -> dict[str, Any]:
    """Strict JSON schema payload for response_format.json_schema."""
    if expected_items is not None and expected_items < 1:
        raise ValueError("expected_items must be >= 1")

    schema = EntitySummaryBatch.model_json_schema()
    _force_additional_properties_false(schema)

    defs = schema.get("$defs") or schema.get("definitions") or {}
    item_def = defs.get("EntitySummaryOutputItem")
    if isinstance(item_def, dict):
        item_def["required"] = list(_OUTPUT_ITEM_REQUIRED_FIELDS)
        item_def["additionalProperties"] = False

    schema["required"] = ["items"]
    schema["additionalProperties"] = False
    items_schema = schema.get("properties", {}).get("items")
    if expected_items is not None and isinstance(items_schema, dict):
        items_schema["minItems"] = expected_items
        items_schema["maxItems"] = expected_items

    return {
        "name": "entity_summary_batch",
        "schema": schema,
    }
