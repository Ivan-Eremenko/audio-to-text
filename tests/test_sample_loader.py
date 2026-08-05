"""Tests for sample manifest loader."""

from __future__ import annotations

import pytest

from src.datasets.sample_loader import list_samples, load_sample
from tests.fixture_paths import SAMPLE_ID, SAMPLES_DIR, TRANSCRIPT_ID


def test_list_samples_reads_manifest() -> None:
    samples = list_samples(SAMPLES_DIR)
    ids = {sample.sample_id for sample in samples}
    assert SAMPLE_ID in ids


def test_load_demo_meeting_returns_meeting_transcript() -> None:
    loaded = load_sample(SAMPLE_ID, samples_dir=SAMPLES_DIR)
    assert loaded.metadata.sample_id == SAMPLE_ID
    assert loaded.transcript.transcript_id == TRANSCRIPT_ID
    assert len(loaded.transcript.segments) > 0


def test_load_unknown_sample_raises_key_error() -> None:
    with pytest.raises(KeyError, match="Unknown sample_id"):
        load_sample("does_not_exist", samples_dir=SAMPLES_DIR)
