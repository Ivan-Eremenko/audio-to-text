"""Versioned embedding cohort registry loaded from configs/embedding_cohort.yaml."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from src.embeddings.errors import EmbeddingConfigError

EMBEDDING_PIPELINE_VERSION = "entity-embedding-v1"
EMBEDDING_VECTOR_DIMENSIONS = 1024
NORMALIZATION_VERSION = "l2-v1"
TRUNCATION_POLICY_HEAD = "tokenizer_head_v1"
DEVICE_POLICY_CANONICAL = "cpu_float32_canonical"
DEFAULT_CONFIG_PATH = Path("configs/embedding_cohort.yaml")

FLOATING_REVISIONS = frozenset({"main", "master", "latest", "head"})
PREFIX_POLICIES = frozenset(
    {
        "none",
        "query_colon",
        "passage_colon",
        "search_query_colon",
        "classification_colon",
    }
)
PREFIX_STRINGS: dict[str, str] = {
    "none": "",
    "query_colon": "query: ",
    "passage_colon": "passage: ",
    "search_query_colon": "search_query: ",
    "classification_colon": "classification: ",
}

_SHA1_HEX_LEN = 40


@dataclass(frozen=True)
class EmbeddingCohort:
    """Comparable embedding identity. Retrieval may mix only identical cohorts."""

    cohort_id: str
    model_id: str
    model_revision: str
    dimensions: int
    normalization_version: str
    input_prefix_policy: str
    max_input_tokens: int
    truncation_policy: str
    pipeline_version: str
    batch_size: int
    device_policy: str
    enqueue_enabled: bool
    license: str = ""
    role: str = ""
    notes: str = ""

    @property
    def prefix(self) -> str:
        return PREFIX_STRINGS[self.input_prefix_policy]

    def identity_tuple(self) -> tuple:
        return (
            self.model_id,
            self.model_revision,
            self.dimensions,
            self.normalization_version,
            self.input_prefix_policy,
            self.max_input_tokens,
            self.truncation_policy,
        )

    def snapshot_dict(self) -> dict[str, Any]:
        return {
            "cohort_id": self.cohort_id,
            "model_id": self.model_id,
            "model_revision": self.model_revision,
            "dimensions": self.dimensions,
            "normalization_version": self.normalization_version,
            "input_prefix_policy": self.input_prefix_policy,
            "max_input_tokens": self.max_input_tokens,
            "truncation_policy": self.truncation_policy,
            "pipeline_version": self.pipeline_version,
            "batch_size": self.batch_size,
            "device_policy": self.device_policy,
            "enqueue_enabled": self.enqueue_enabled,
        }


def prefix_for_policy(policy: str) -> str:
    if policy not in PREFIX_STRINGS:
        raise EmbeddingConfigError(f"unknown input_prefix_policy: {policy}")
    return PREFIX_STRINGS[policy]


def require_pinned_revision(revision: str, *, field_name: str = "model_revision") -> str:
    value = (revision or "").strip()
    if not value:
        raise EmbeddingConfigError(f"{field_name} must be a non-empty git commit SHA")
    if value.lower() in FLOATING_REVISIONS:
        raise EmbeddingConfigError(
            f"{field_name} must not be a floating ref ({value!r}); pin a commit SHA"
        )
    if len(value) != _SHA1_HEX_LEN or any(ch not in "0123456789abcdef" for ch in value.lower()):
        raise EmbeddingConfigError(
            f"{field_name} must be a 40-character lowercase git commit SHA"
        )
    return value.lower()


def _config_path(config_path: Path | str | None = None) -> Path:
    if config_path is not None:
        return Path(config_path)
    try:
        from django.conf import settings

        if getattr(settings, "configured", False):
            return Path(settings.BASE_DIR) / DEFAULT_CONFIG_PATH
    except Exception:  # noqa: BLE001 - Django may be unconfigured
        pass
    return DEFAULT_CONFIG_PATH


def load_embedding_registry(
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    path = _config_path(config_path)
    if not path.is_file():
        raise EmbeddingConfigError(f"embedding registry not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise EmbeddingConfigError("embedding registry must be a mapping")
    return raw


def _cohort_from_mapping(cohort_id: str, spec: dict[str, Any], defaults: dict[str, Any]) -> EmbeddingCohort:
    merged = {**defaults, **spec}
    revision = require_pinned_revision(str(merged.get("model_revision") or ""))
    policy = str(merged.get("input_prefix_policy") or "").strip()
    if policy not in PREFIX_POLICIES:
        raise EmbeddingConfigError(
            f"cohort {cohort_id}: unknown input_prefix_policy {policy!r}"
        )
    truncation = str(merged.get("truncation_policy") or "").strip()
    if truncation != TRUNCATION_POLICY_HEAD:
        raise EmbeddingConfigError(
            f"cohort {cohort_id}: unsupported truncation_policy {truncation!r}"
        )
    dimensions = int(merged.get("dimensions") or 0)
    if dimensions <= 0:
        raise EmbeddingConfigError(f"cohort {cohort_id}: dimensions must be > 0")
    max_tokens = int(merged.get("max_input_tokens") or 0)
    if max_tokens < 8:
        raise EmbeddingConfigError(f"cohort {cohort_id}: max_input_tokens must be >= 8")
    batch_size = int(merged.get("batch_size") or 1)
    if batch_size < 1:
        raise EmbeddingConfigError(f"cohort {cohort_id}: batch_size must be >= 1")
    model_id = str(merged.get("model_id") or "").strip()
    if not model_id:
        raise EmbeddingConfigError(f"cohort {cohort_id}: model_id is required")
    return EmbeddingCohort(
        cohort_id=cohort_id,
        model_id=model_id,
        model_revision=revision,
        dimensions=dimensions,
        normalization_version=str(
            merged.get("normalization_version") or NORMALIZATION_VERSION
        ).strip(),
        input_prefix_policy=policy,
        max_input_tokens=max_tokens,
        truncation_policy=truncation,
        pipeline_version=str(
            merged.get("pipeline_version") or EMBEDDING_PIPELINE_VERSION
        ).strip(),
        batch_size=batch_size,
        device_policy=str(
            merged.get("device_policy") or DEVICE_POLICY_CANONICAL
        ).strip(),
        enqueue_enabled=bool(merged.get("enqueue_enabled", True)),
        license=str(merged.get("license") or "").strip(),
        role=str(merged.get("role") or "").strip(),
        notes=str(merged.get("notes") or "").strip(),
    )


def load_embedding_candidates(
    config_path: Path | str | None = None,
) -> dict[str, EmbeddingCohort]:
    raw = load_embedding_registry(config_path)
    defaults = dict((raw.get("defaults") or {}).get("embedding") or {})
    candidates = raw.get("embedding_candidates") or {}
    if not isinstance(candidates, dict) or not candidates:
        raise EmbeddingConfigError("embedding_candidates is empty")
    return {
        cohort_id: _cohort_from_mapping(cohort_id, spec or {}, defaults)
        for cohort_id, spec in candidates.items()
    }


def load_embedding_cohort(
    cohort_id: str,
    config_path: Path | str | None = None,
) -> EmbeddingCohort:
    candidates = load_embedding_candidates(config_path)
    if cohort_id not in candidates:
        known = ", ".join(sorted(candidates))
        raise EmbeddingConfigError(f"unknown embedding cohort {cohort_id!r}; known: {known}")
    return candidates[cohort_id]


def load_production_embedding_cohort(
    config_path: Path | str | None = None,
) -> EmbeddingCohort:
    raw = load_embedding_registry(config_path)
    defaults = dict((raw.get("defaults") or {}).get("embedding") or {})
    production_id = str(defaults.get("production_cohort_id") or "").strip()
    if not production_id:
        raise EmbeddingConfigError(
            "defaults.embedding.production_cohort_id is not set; "
            "pin a cohort after a reproducible benchmark"
        )
    cohort = load_embedding_cohort(production_id, config_path)
    if cohort.dimensions != EMBEDDING_VECTOR_DIMENSIONS:
        raise EmbeddingConfigError(
            "production cohort dimensions must match EntitySummary VectorField "
            f"({EMBEDDING_VECTOR_DIMENSIONS}); got {cohort.dimensions}"
        )
    return cohort


def load_meeting_context_embedding_cohort(
    config_path: Path | str | None = None,
) -> EmbeddingCohort:
    """Production E5 identity with meeting-context pipeline_version (ADR-016)."""
    from src.contracts.meeting_context import MEETING_CONTEXT_EMBEDDING_PIPELINE_VERSION

    production = load_production_embedding_cohort(config_path)
    raw = load_embedding_registry(config_path)
    spec = raw.get("meeting_context") if isinstance(raw.get("meeting_context"), dict) else {}
    pipeline = str(
        spec.get("embedding_pipeline_version") or MEETING_CONTEXT_EMBEDDING_PIPELINE_VERSION
    ).strip()
    if not pipeline:
        pipeline = MEETING_CONTEXT_EMBEDDING_PIPELINE_VERSION
    return replace(
        production,
        cohort_id=f"{production.cohort_id}-meeting-context",
        pipeline_version=pipeline,
        notes="MeetingSummary topic embedding. Do not mix with EntitySummary rows.",
    )


def load_benchmark_gates(
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    raw = load_embedding_registry(config_path)
    spec = raw.get("embedding_benchmark") or {}
    gates = dict(spec.get("gates") or {})
    required = (
        "recall_at_k",
        "recall_at_k_critical_slice",
        "mrr_at_k",
        "min_challenge_pair_share",
        "min_slice_size",
    )
    missing = [name for name in required if name not in gates]
    if missing:
        raise EmbeddingConfigError(
            "embedding_benchmark.gates missing: " + ", ".join(missing)
        )
    return {
        "k": int(spec.get("k") or 10),
        "fixture": str(spec.get("fixture") or ""),
        "gates": {name: float(gates[name]) for name in required},
        "critical_slices": list(spec.get("critical_slices") or []),
        "cosine_accelerator_tolerance": float(
            spec.get("cosine_accelerator_tolerance") or 0.02
        ),
        "topk_stability_min_overlap": float(
            spec.get("topk_stability_min_overlap") or 0.8
        ),
    }
