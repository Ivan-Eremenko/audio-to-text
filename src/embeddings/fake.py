"""Deterministic embedding provider for tests (no sentence-transformers)."""

from __future__ import annotations

import hashlib
import math

from src.embeddings.cohort import EmbeddingCohort
from src.embeddings.input import (
    PreparedEmbeddingInput,
    WhitespaceTokenizer,
    prepare_embedding_input,
)
from src.embeddings.provider import validate_embedding_vector


def _stable_unit_vector(text: str, dimensions: int) -> list[float]:
    """Bag-of-token hashing so shared words raise cosine similarity."""
    values = [0.0] * dimensions
    tokens = text.lower().split()
    if not tokens:
        tokens = ["empty"]
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        values[index] += sign
    norm = math.sqrt(sum(value * value for value in values)) or 1.0
    return [value / norm for value in values]


class FakeEmbeddingProvider:
    """CPU-only provider used by unit tests and `--encoder fake` benchmarks."""

    def __init__(self, *, tokenizer: WhitespaceTokenizer | None = None):
        self._tokenizer = tokenizer or WhitespaceTokenizer()

    def tokenizer(self) -> WhitespaceTokenizer:
        return self._tokenizer

    def prepare(self, summary_text: str, cohort: EmbeddingCohort) -> PreparedEmbeddingInput:
        return prepare_embedding_input(summary_text, cohort, self._tokenizer)

    def encode_prepared(
        self,
        prepared: list[PreparedEmbeddingInput],
        cohort: EmbeddingCohort,
    ) -> list[list[float]]:
        vectors = []
        for item in prepared:
            raw = _stable_unit_vector(item.model_input, cohort.dimensions)
            vectors.append(validate_embedding_vector(raw, dimensions=cohort.dimensions))
        return vectors
