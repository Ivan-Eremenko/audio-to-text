"""Embedding provider protocol, vector checks, and local sentence-transformers runtime."""

from __future__ import annotations

import math
import os
from typing import Protocol

from src.embeddings.cohort import DEVICE_POLICY_CANONICAL, EmbeddingCohort
from src.embeddings.errors import (
    EmbeddingConfigError,
    EmbeddingDeviceError,
    EmbeddingTransientError,
    EmbeddingValidationError,
)
from src.embeddings.input import (
    PreparedEmbeddingInput,
    TokenizerAdapter,
    prepare_embedding_input,
)

CANONICAL_DEVICE = "cpu"
ACCELERATOR_DEVICES = frozenset({"mps", "cuda"})
COSINE_NORM_TOLERANCE = 1e-3


class EmbeddingProvider(Protocol):
    def prepare(self, summary_text: str, cohort: EmbeddingCohort) -> PreparedEmbeddingInput: ...

    def encode_prepared(
        self,
        prepared: list[PreparedEmbeddingInput],
        cohort: EmbeddingCohort,
    ) -> list[list[float]]: ...


def l2_normalize(vector: list[float]) -> list[float]:
    norm_sq = sum(value * value for value in vector)
    if not math.isfinite(norm_sq) or norm_sq <= 0.0:
        raise EmbeddingValidationError("embedding must have a positive finite L2 norm")
    norm = math.sqrt(norm_sq)
    return [value / norm for value in vector]


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise EmbeddingValidationError("cosine similarity requires equal dimensions")
    return sum(a * b for a, b in zip(left, right, strict=True))


def validate_embedding_vector(
    vector: list[float],
    *,
    dimensions: int,
) -> list[float]:
    if len(vector) != dimensions:
        raise EmbeddingValidationError(
            f"embedding dimension {len(vector)} != expected {dimensions}"
        )
    if any(not math.isfinite(value) for value in vector):
        raise EmbeddingValidationError("embedding contains non-finite values")
    normalized = l2_normalize(vector)
    norm = math.sqrt(sum(value * value for value in normalized))
    if abs(norm - 1.0) > COSINE_NORM_TOLERANCE:
        raise EmbeddingValidationError("embedding failed L2 normalization")
    return normalized


def _device_from_django_settings() -> str:
    try:
        from django.conf import settings

        if getattr(settings, "configured", False):
            return str(getattr(settings, "ENTITY_EMBEDDING_DEVICE", "") or "").strip().lower()
    except Exception:  # noqa: BLE001 - Django may be unconfigured
        return ""
    return ""


def resolve_device(requested: str | None = None, *, cohort: EmbeddingCohort | None = None) -> str:
    """Canonical device is CPU. Accelerators require an explicit choice."""
    explicit = (
        requested
        or os.getenv("ENTITY_EMBEDDING_DEVICE")
        or _device_from_django_settings()
        or ""
    ).strip().lower()
    policy = (cohort.device_policy if cohort is not None else DEVICE_POLICY_CANONICAL).strip()
    if not explicit:
        if policy and policy != DEVICE_POLICY_CANONICAL and policy in ACCELERATOR_DEVICES:
            explicit = policy
        else:
            explicit = CANONICAL_DEVICE
    if explicit in {"auto", "canonical", DEVICE_POLICY_CANONICAL}:
        return CANONICAL_DEVICE
    if explicit == CANONICAL_DEVICE:
        return CANONICAL_DEVICE
    if explicit in ACCELERATOR_DEVICES:
        return explicit
    raise EmbeddingDeviceError(
        f"unsupported embedding device {explicit!r}; use cpu, mps, or cuda"
    )


class HuggingFaceTokenizerAdapter:
    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def decode(self, token_ids) -> str:
        return str(self._tokenizer.decode(list(token_ids), skip_special_tokens=True))


class SentenceTransformerEmbeddingProvider:
    """Local sentence-transformers encoder. Import is deferred for web-only envs."""

    def __init__(
        self,
        cohort: EmbeddingCohort,
        *,
        device: str | None = None,
        model=None,
    ):
        self.cohort = cohort
        self.device = resolve_device(device, cohort=cohort)
        self._model = model
        self._tokenizer: TokenizerAdapter | None = None

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingConfigError(
                "sentence-transformers is required for live EntitySummary embeddings"
            ) from exc
        try:
            self._model = SentenceTransformer(
                self.cohort.model_id,
                revision=self.cohort.model_revision,
                device=self.device,
                trust_remote_code=False,
            )
        except Exception as exc:  # noqa: BLE001 - wrap download/runtime errors
            message = str(exc).lower()
            if "out of memory" in message or "oom" in message:
                raise EmbeddingTransientError(str(exc)) from exc
            raise EmbeddingConfigError(
                f"failed to load {self.cohort.model_id}@{self.cohort.model_revision}: {exc}"
            ) from exc
        if hasattr(self._model, "max_seq_length"):
            self._model.max_seq_length = self.cohort.max_input_tokens
        return self._model

    def tokenizer(self) -> TokenizerAdapter:
        if self._tokenizer is None:
            model = self._load_model()
            self._tokenizer = HuggingFaceTokenizerAdapter(model.tokenizer)
        return self._tokenizer

    def prepare(self, summary_text: str, cohort: EmbeddingCohort) -> PreparedEmbeddingInput:
        return prepare_embedding_input(summary_text, cohort, self.tokenizer())

    def encode_prepared(
        self,
        prepared: list[PreparedEmbeddingInput],
        cohort: EmbeddingCohort,
    ) -> list[list[float]]:
        if not prepared:
            return []
        model = self._load_model()
        texts = [item.model_input for item in prepared]
        try:
            raw = model.encode(
                texts,
                batch_size=max(1, min(cohort.batch_size, len(texts))),
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
        except Exception as exc:  # noqa: BLE001 - classify retry vs config
            message = str(exc).lower()
            if any(token in message for token in ("out of memory", "oom", "mps backend")):
                raise EmbeddingTransientError(str(exc)) from exc
            raise
        vectors: list[list[float]] = []
        for row in raw:
            values = [float(value) for value in row.tolist()]
            vectors.append(validate_embedding_vector(values, dimensions=cohort.dimensions))
        return vectors
