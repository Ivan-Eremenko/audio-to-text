"""Tests for sample manifest loader."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.datasets.sample_loader import list_samples, load_sample

SAMPLES_DIR = Path("tests/fixtures/samples")


def test_list_samples_reads_manifest() -> None:
    samples = list_samples(SAMPLES_DIR)
    ids = {sample.sample_id for sample in samples}
    assert "demo_meeting" in ids
    if (SAMPLES_DIR / "GenBI_020426.json").exists():
        assert "genbi_020426" in ids


def test_load_demo_meeting_returns_meeting_transcript() -> None:
    sample_path = SAMPLES_DIR / "Demo_meeting.json"
    if not sample_path.exists():
        pytest.skip(f"Sample not found: {sample_path}")

    loaded = load_sample("demo_meeting", samples_dir=SAMPLES_DIR)
    assert loaded.metadata.sample_id == "demo_meeting"
    assert loaded.transcript.transcript_id == "Demo_meeting"
    assert len(loaded.transcript.segments) > 0


def test_load_unknown_sample_raises_key_error() -> None:
    with pytest.raises(KeyError, match="Unknown sample_id"):
        load_sample("does_not_exist", samples_dir=SAMPLES_DIR)
