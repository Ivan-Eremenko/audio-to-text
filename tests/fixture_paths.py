"""Shared paths for synthetic test fixtures (no private datasets/)."""

from __future__ import annotations

from pathlib import Path

FIXTURES_DIR = Path("tests/fixtures")
SAMPLES_DIR = FIXTURES_DIR / "samples"
SAMPLE_PATH = SAMPLES_DIR / "Demo_meeting.json"
GOLD_PATH = FIXTURES_DIR / "ner_gold" / "demo_meeting_mentions.jsonl"
SAMPLE_ID = "demo_meeting"
TRANSCRIPT_ID = "Demo_meeting"
