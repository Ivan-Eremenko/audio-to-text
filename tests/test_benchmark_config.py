"""Tests for experiment registry loading."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("yaml")
pytestmark = pytest.mark.ml

from src.llm.experiments_config import load_experiment, load_experiments_registry
from tests.fixture_paths import GOLD_PATH, SAMPLE_ID, SAMPLES_DIR

CONFIG = Path("configs/ner_experiments.yaml")
GOLD_DIR = GOLD_PATH.parent


@pytest.mark.skipif(not CONFIG.exists(), reason="config missing")
def test_load_all_experiments() -> None:
    registry = load_experiments_registry(CONFIG)
    assert set(registry) == {"E1", "E2", "E3", "E4", "E5"}


@pytest.mark.skipif(not CONFIG.exists(), reason="config missing")
def test_e5_history_prompt() -> None:
    spec = load_experiment("E5", CONFIG)
    assert spec.prompt_version == "writer-v3.3-history-context"
    assert spec.disable_thinking is True


@pytest.mark.skipif(not CONFIG.exists(), reason="config missing")
def test_e1_model_id() -> None:
    spec = load_experiment("E1", CONFIG)
    assert spec.model_id == "google/gemma-4-e4b"
    assert spec.use_json_object_format is False
    assert spec.max_tokens == 2500


@pytest.mark.skipif(not CONFIG.exists(), reason="config missing")
def test_e2_max_tokens() -> None:
    spec = load_experiment("E2", CONFIG)
    assert spec.model_id == "qwen/qwen3.5-9b"
    assert spec.temperature == 0
    assert spec.max_tokens == 2000
    assert spec.disable_thinking is True


@pytest.mark.skipif(not CONFIG.exists(), reason="config missing")
def test_benchmark_dry_run(tmp_path: Path) -> None:
    from src.ner.benchmark import run_benchmark

    summary = run_benchmark(
        experiment_id="E1",
        sample_ids=[SAMPLE_ID],
        samples_dir=SAMPLES_DIR,
        gold_dir=GOLD_DIR,
        limit_turns=1,
        dry_run=True,
        artifacts_dir=tmp_path / "traces",
    )
    assert summary["dry_run"] is True
    assert summary["experiment_id"] == "E1"


@pytest.mark.skipif(not CONFIG.exists(), reason="config missing")
def test_benchmark_gold_draft_dry_run(tmp_path: Path) -> None:
    from src.ner.benchmark import run_benchmark

    drafts_dir = tmp_path / "drafts"
    summary = run_benchmark(
        experiment_id="E1",
        sample_ids=[SAMPLE_ID],
        samples_dir=SAMPLES_DIR,
        gold_dir=GOLD_DIR,
        limit_turns=1,
        dry_run=True,
        gold_draft=True,
        drafts_dir=drafts_dir,
        artifacts_dir=tmp_path / "traces",
    )

    assert summary["gold_draft"] is True
    assert summary["metrics"] is None
    assert (drafts_dir / f"E1_{SAMPLE_ID}_draft.jsonl").exists()
    assert (drafts_dir / "E1_draft_summary.json").exists()
