"""Stored embedding provenance. Independent of any retrieval or verifier contract."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


class EmbeddingProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    dimensions: int = Field(gt=0)
    normalization_version: str = Field(min_length=1)
    input_hash: str
    input_prefix_policy: str | None = None
    max_input_tokens: int | None = Field(default=None, ge=1)
    truncation_policy: str | None = None
    source_text_hash: str | None = None
    model_input_hash: str | None = None
    input_truncated: bool | None = None
    pipeline_version: str | None = None

    @field_validator("model_id", "model_revision", "normalization_version")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must be non-empty")
        return stripped

    @field_validator("input_prefix_policy", "truncation_policy", "pipeline_version")
    @classmethod
    def _strip_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("input_hash")
    @classmethod
    def _hash_format(cls, value: str) -> str:
        if not _SHA256_HEX_RE.fullmatch(value):
            raise ValueError("input_hash must be a lowercase SHA-256 hex digest")
        return value

    @field_validator("source_text_hash", "model_input_hash")
    @classmethod
    def _optional_hash(cls, value: str | None) -> str | None:
        if value is None or value == "":
            return None
        if not _SHA256_HEX_RE.fullmatch(value):
            raise ValueError("hash must be a lowercase SHA-256 hex digest")
        return value

    @model_validator(mode="after")
    def _align_input_hashes(self) -> "EmbeddingProvenance":
        if self.model_input_hash is None:
            self.model_input_hash = self.input_hash
        elif self.model_input_hash != self.input_hash:
            raise ValueError("model_input_hash must match input_hash")
        return self
