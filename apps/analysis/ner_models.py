"""Helpers for listing local LLM models available to live NER."""

from __future__ import annotations

from dataclasses import dataclass

from src.llm.experiments_config import DEFAULT_CONFIG_PATH, load_experiment
from src.llm.providers.openai_compatible_provider import OpenAICompatibleProvider


@dataclass(frozen=True)
class NerModelCatalog:
    """Loaded model ids for the live NER start-form dropdown."""

    models: tuple[str, ...]
    default_model_id: str
    error: str = ""


def default_ner_model_id(*, experiment_id: str | None = None) -> str:
    """Resolve the experiment default model id (env overrides applied)."""
    exp_id = (experiment_id or "").strip() or "E5"
    try:
        return load_experiment(exp_id, DEFAULT_CONFIG_PATH).model_id
    except Exception:  # noqa: BLE001 - UI fallback when config is missing
        return ""


def load_ner_model_catalog(
    *,
    experiment_id: str | None = None,
    provider: OpenAICompatibleProvider | None = None,
) -> NerModelCatalog:
    """
    Fetch READY (loaded) model ids from the local OpenAI-compatible server.

    On transport/API failure returns an empty catalog with ``error`` set so the
    Process form can still run with the experiment default.
    """
    default_model_id = default_ner_model_id(experiment_id=experiment_id)
    llm = provider or OpenAICompatibleProvider()
    try:
        models = tuple(llm.list_models())
    except Exception as exc:  # noqa: BLE001 - surface unreachable local LLM in UI
        return NerModelCatalog(
            models=(),
            default_model_id=default_model_id,
            error=str(exc)[:200],
        )

    selected = default_model_id if default_model_id in models else (
        models[0] if models else default_model_id
    )
    return NerModelCatalog(
        models=models,
        default_model_id=selected,
        error="" if models else "No READY (loaded) models reported by the local LLM server.",
    )


def normalize_requested_model_id(value) -> str | None:
    """Return a trimmed model id or ``None`` when empty/invalid."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or len(text) > 200:
        return None
    return text
