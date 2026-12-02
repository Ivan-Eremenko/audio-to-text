"""Helpers for listing local LLM models available to meeting-context generation."""

from __future__ import annotations

import os
from dataclasses import dataclass

from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider


@dataclass(frozen=True)
class MeetingContextModelCatalog:
    """Loaded model ids for the meeting-context start-form dropdown."""

    models: tuple[str, ...]
    default_model_id: str
    error: str = ""


def default_meeting_context_model_id() -> str:
    """Resolve MEETING_CONTEXT_MODEL, then ENTITY_SUMMARY_MODEL, if set."""
    env_model = (os.getenv("MEETING_CONTEXT_MODEL") or "").strip()
    if env_model:
        return env_model
    return (os.getenv("ENTITY_SUMMARY_MODEL") or "").strip()


def load_meeting_context_model_catalog(
    *,
    provider: OpenAICompatibleProvider | None = None,
) -> MeetingContextModelCatalog:
    """
    Fetch READY (loaded) model ids from the local OpenAI-compatible server.

    Selection matches ``resolve_meeting_context_model``: env override if it is
    READY, otherwise the first READY model. Transport failures return an empty
    catalog with ``error`` set so the start form can disable itself.
    """
    default_model_id = default_meeting_context_model_id()
    llm = provider or OpenAICompatibleProvider()
    try:
        models = tuple(llm.list_models(ready_only=True))
    except Exception as exc:  # noqa: BLE001 - surface unreachable local LLM in UI
        return MeetingContextModelCatalog(
            models=(),
            default_model_id=default_model_id,
            error=str(exc)[:200],
        )

    selected = default_model_id if default_model_id in models else (
        models[0] if models else default_model_id
    )
    return MeetingContextModelCatalog(
        models=models,
        default_model_id=selected,
        error="" if models else "No READY (loaded) models reported by the local LLM server.",
    )


def meeting_context_model_is_ready(
    model_id: str | None,
    *,
    catalog: MeetingContextModelCatalog | None = None,
    provider: OpenAICompatibleProvider | None = None,
) -> bool:
    """True when ``model_id`` is a READY model from the current catalog."""
    requested = (model_id or "").strip()
    if not requested:
        return False
    loaded = catalog or load_meeting_context_model_catalog(provider=provider)
    return requested in loaded.models
