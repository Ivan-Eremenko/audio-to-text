"""Helpers for listing local LLM models available to EntitySummary generation."""

from __future__ import annotations

import os
from dataclasses import dataclass

from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider


@dataclass(frozen=True)
class EntitySummaryModelCatalog:
    """Loaded model ids for the entity-summary start-form dropdown."""

    models: tuple[str, ...]
    default_model_id: str
    error: str = ""


def default_entity_summary_model_id() -> str:
    """Resolve ENTITY_SUMMARY_MODEL env override, if any."""
    return (os.getenv("ENTITY_SUMMARY_MODEL") or "").strip()


def load_entity_summary_model_catalog(
    *,
    provider: OpenAICompatibleProvider | None = None,
) -> EntitySummaryModelCatalog:
    """
    Fetch READY (loaded) model ids from the local OpenAI-compatible server.

    On transport/API failure returns an empty catalog with ``error`` set so the
    Process form can still run with the env default.
    """
    default_model_id = default_entity_summary_model_id()
    llm = provider or OpenAICompatibleProvider()
    try:
        models = tuple(llm.list_models(ready_only=True))
    except Exception as exc:  # noqa: BLE001 - surface unreachable local LLM in UI
        return EntitySummaryModelCatalog(
            models=(),
            default_model_id=default_model_id,
            error=str(exc)[:200],
        )

    selected = default_model_id if default_model_id in models else (
        models[0] if models else default_model_id
    )
    return EntitySummaryModelCatalog(
        models=models,
        default_model_id=selected,
        error="" if models else "No READY (loaded) models reported by the local LLM server.",
    )


def entity_summary_lm_available(
    *,
    provider: OpenAICompatibleProvider | None = None,
) -> bool:
    """True when ENTITY_SUMMARY_MODEL is set or a READY model is listed."""
    if default_entity_summary_model_id():
        return True
    catalog = load_entity_summary_model_catalog(provider=provider)
    return bool(catalog.models)
