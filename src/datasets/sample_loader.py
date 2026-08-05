"""Load canonical transcript samples from ``datasets/samples/``."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.contracts.transcript import MeetingTranscript

MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class SampleMetadata:
    sample_id: str
    file: str
    language: str | None = None
    domain: str | None = None
    description: str | None = None


@dataclass(frozen=True)
class LoadedSample:
    metadata: SampleMetadata
    transcript: MeetingTranscript


def _samples_dir(samples_dir: Path | str) -> Path:
    return Path(samples_dir)


def _manifest_path(samples_dir: Path) -> Path:
    return samples_dir / MANIFEST_FILENAME


def _read_manifest(samples_dir: Path) -> list[dict[str, Any]]:
    path = _manifest_path(samples_dir)
    if not path.exists():
        raise FileNotFoundError(f"Sample manifest not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected manifest array in {path}")
    return raw


def _entry_to_metadata(entry: dict[str, Any]) -> SampleMetadata:
    sample_id = entry.get("sample_id")
    file_name = entry.get("file")
    if not sample_id or not file_name:
        raise ValueError(f"Manifest entry must include sample_id and file: {entry}")
    return SampleMetadata(
        sample_id=str(sample_id),
        file=str(file_name),
        language=entry.get("language"),
        domain=entry.get("domain"),
        description=entry.get("description"),
    )


def list_samples(samples_dir: Path | str = "datasets/samples") -> list[SampleMetadata]:
    """Return manifest entries whose JSON files exist on disk."""
    root = _samples_dir(samples_dir)
    result: list[SampleMetadata] = []
    for entry in _read_manifest(root):
        metadata = _entry_to_metadata(entry)
        if (root / metadata.file).exists():
            result.append(metadata)
    return result


def load_sample(
    sample_id: str,
    samples_dir: Path | str = "datasets/samples",
) -> LoadedSample:
    """Load a sample by id and normalize to ``MeetingTranscript``."""
    root = _samples_dir(samples_dir)
    metadata: SampleMetadata | None = None
    for entry in _read_manifest(root):
        candidate = _entry_to_metadata(entry)
        if candidate.sample_id == sample_id:
            metadata = candidate
            break

    if metadata is None:
        known = [m.sample_id for m in list_samples(root)]
        raise KeyError(
            f"Unknown sample_id: {sample_id!r}. Known samples: {known}"
        )

    sample_path = root / metadata.file
    if not sample_path.exists():
        raise FileNotFoundError(
            f"Sample file for {sample_id!r} not found: {sample_path}"
        )

    payload = json.loads(sample_path.read_text(encoding="utf-8"))
    transcript = MeetingTranscript.from_pipeline_output(payload)
    return LoadedSample(metadata=metadata, transcript=transcript)
