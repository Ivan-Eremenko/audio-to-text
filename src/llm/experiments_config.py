"""Load NER experiment registry from configs/ner_experiments.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/ner_experiments.yaml")


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    model_id: str
    prompt_version: str
    runtime: str
    so_mode: str
    description: str
    temperature: float
    max_tokens: int
    use_json_object_format: bool
    disable_thinking: bool


def _env_override_model_id(experiment_id: str) -> str | None:
    key = f"NER_{experiment_id}_MODEL_ID"
    return os.getenv(key) or None


def load_experiments_registry(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> dict[str, ExperimentSpec]:
    path = Path(config_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults: dict[str, Any] = raw.get("defaults") or {}
    experiments: dict[str, ExperimentSpec] = {}

    for experiment_id, spec in (raw.get("experiments") or {}).items():
        merged = {**defaults, **spec}
        model_id = _env_override_model_id(experiment_id) or str(merged["model_id"])
        experiments[experiment_id] = ExperimentSpec(
            experiment_id=experiment_id,
            model_id=model_id,
            prompt_version=str(merged.get("prompt_version", "writer-v2-windowed-context")),
            runtime=str(merged.get("runtime", "lm_studio")),
            so_mode=str(merged.get("so_mode", "prompt_pydantic_repair")),
            description=str(merged.get("description", "")),
            temperature=float(merged.get("temperature", 0.1)),
            max_tokens=int(merged.get("max_tokens", 2500)),
            use_json_object_format=bool(merged.get("use_json_object_format", False)),
            disable_thinking=bool(merged.get("disable_thinking", False)),
        )
    return experiments


def load_experiment(
    experiment_id: str,
    config_path: Path | str = DEFAULT_CONFIG_PATH,
) -> ExperimentSpec:
    registry = load_experiments_registry(config_path)
    if experiment_id not in registry:
        known = ", ".join(sorted(registry))
        raise KeyError(f"Unknown experiment {experiment_id!r}; known: {known}")
    return registry[experiment_id]
