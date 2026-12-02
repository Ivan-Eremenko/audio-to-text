"""Deterministic model-input preparation: prefix, truncation, dual hashes."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from src.embeddings.cohort import (
    TRUNCATION_POLICY_HEAD,
    EmbeddingCohort,
    prefix_for_policy,
)
from src.embeddings.errors import EmbeddingConfigError


@runtime_checkable
class TokenizerAdapter(Protocol):
    def encode(self, text: str) -> Sequence: ...

    def decode(self, token_ids: Sequence) -> str: ...


class WhitespaceTokenizer:
    """Round-trip tokenizer for tests: tokens are whitespace-separated strings."""

    def encode(self, text: str) -> list[str]:
        if not text:
            return []
        return text.split(" ")

    def decode(self, token_ids: Sequence) -> str:
        return " ".join(str(token) for token in token_ids)


@dataclass(frozen=True)
class PreparedEmbeddingInput:
    source_text: str
    model_input: str
    source_text_hash: str
    model_input_hash: str
    source_token_count: int
    input_truncated: bool
    prefix_policy: str
    truncation_policy: str
    max_input_tokens: int


def normalize_position_text(text: str) -> str:
    """Strip and collapse internal whitespace for hashing."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("position_text must be non-empty")
    return " ".join(stripped.split())


def hash_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prepare_embedding_input(
    summary_text: str,
    cohort: EmbeddingCohort,
    tokenizer: TokenizerAdapter,
) -> PreparedEmbeddingInput:
    """Build the exact string that will be encoded, with audit hashes."""
    normalized = normalize_position_text(summary_text)
    prefix = prefix_for_policy(cohort.input_prefix_policy)
    prefixed = f"{prefix}{normalized}" if prefix else normalized
    token_ids = tokenizer.encode(prefixed)
    source_token_count = len(token_ids)
    if cohort.truncation_policy != TRUNCATION_POLICY_HEAD:
        raise EmbeddingConfigError(
            f"unsupported truncation_policy: {cohort.truncation_policy}"
        )
    if source_token_count > cohort.max_input_tokens:
        if not token_ids[: cohort.max_input_tokens]:
            raise EmbeddingConfigError("truncation produced an empty model input")
        model_input = tokenizer.decode(token_ids[: cohort.max_input_tokens])
        truncated = True
    else:
        model_input = prefixed
        truncated = False
    if not model_input.strip():
        raise EmbeddingConfigError("model input is empty after prefix/truncation")
    return PreparedEmbeddingInput(
        source_text=normalized,
        model_input=model_input,
        source_text_hash=hash_utf8(normalized),
        model_input_hash=hash_utf8(model_input),
        source_token_count=source_token_count,
        input_truncated=truncated,
        prefix_policy=cohort.input_prefix_policy,
        truncation_policy=cohort.truncation_policy,
        max_input_tokens=cohort.max_input_tokens,
    )
