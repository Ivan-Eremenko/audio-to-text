"""Meeting-scoped diarization run selection, provenance, and quality gates.

These helpers are intentionally free of SpeechBrain / clustering imports so
unit tests can lock the Purchase 7→2 collapse without loading ML weights.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

_RUN_NAME_PREFIX = "speaker_diarization_"


class DiarizationPolicyError(ValueError):
    """Raised when infer, provenance, or quality policy forbids applying labels."""

    def __init__(self, message: str, *, run_id: str | None = None) -> None:
        super().__init__(message)
        self.run_id = run_id


def compute_audio_fingerprint(audio_path: Path | str) -> dict[str, Any]:
    """Return a cheap identity for an audio file (size + head/tail hash)."""
    path = Path(audio_path)
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        digest.update(handle.read(1_048_576))
        if stat.st_size > 1_048_576 + 65_536:
            handle.seek(max(0, stat.st_size - 65_536))
            digest.update(handle.read(65_536))
    return {
        "path": str(path.resolve()),
        "stem": path.stem,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256_sample": digest.hexdigest(),
    }


def build_artifact_provenance(
    *,
    audio_fingerprint: Mapping[str, Any],
    speechbrain_model_id: str,
    embedding_dim: int,
    meeting_id: str | None = None,
) -> dict[str, Any]:
    return {
        "meeting_id": meeting_id,
        "audio_stem": audio_fingerprint.get("stem"),
        "audio_fingerprint": dict(audio_fingerprint),
        "speechbrain_model_id": speechbrain_model_id,
        "embedding_dim": int(embedding_dim),
    }


def require_explicit_infer_run_id(explicit_run_id: str | None) -> str:
    """Infer must name a run; global best/latest selection is forbidden."""
    run_id = (explicit_run_id or "").strip()
    if not run_id:
        raise DiarizationPolicyError(
            "Diarization infer requires an explicit MLflow run_id from the same "
            "meeting. Global best/latest selection is disabled because a foreign "
            "2-speaker model can outrank a correct meeting-specific run on "
            "gmm_confidence_mean. Retrain this meeting (mode=train) or pass "
            "this meeting's own run_id."
        )
    return run_id


def validate_diarization_cli_args(
    *,
    mode: str,
    run_id: str | None,
    selection_mode: str | None = None,
    metric_name: str | None = None,
) -> None:
    """Reject global best/latest CLI flags and infer without an explicit run."""
    if selection_mode or metric_name:
        raise DiarizationPolicyError(
            "--selection-mode and --metric-name are disabled. "
            "Pass --run-id of this meeting's train run, or use --mode train."
        )
    if mode == "infer":
        require_explicit_infer_run_id(run_id)


def check_artifact_provenance(
    *,
    artifact_metadata: Mapping[str, Any],
    expected: Mapping[str, Any],
) -> None:
    """Reject artifacts trained on a different audio file or embedding model.

    Missing fields on older artifacts are skipped so a known-good Purchase run
    can still be reused; identity is then enforced via run name / meeting plan.
    """
    expected_model = expected.get("speechbrain_model_id")
    artifact_model = artifact_metadata.get("speechbrain_model_id")
    if expected_model and artifact_model and artifact_model != expected_model:
        raise DiarizationPolicyError(
            "Diarization artifact embedding model mismatch: "
            f"expected {expected_model}, got {artifact_model}. Retrain this meeting."
        )

    expected_dim = expected.get("embedding_dim")
    artifact_dim = artifact_metadata.get("embedding_dim")
    if expected_dim is not None and artifact_dim is not None:
        if int(artifact_dim) != int(expected_dim):
            raise DiarizationPolicyError(
                "Diarization artifact embedding dimension mismatch: "
                f"expected {expected_dim}, got {artifact_dim}. Retrain this meeting."
            )

    expected_meeting = expected.get("meeting_id")
    artifact_meeting = artifact_metadata.get("meeting_id")
    if expected_meeting and artifact_meeting and str(artifact_meeting) != str(expected_meeting):
        raise DiarizationPolicyError(
            "Diarization artifact belongs to another meeting "
            f"({artifact_meeting}); current meeting is {expected_meeting}. Retrain."
        )

    expected_stem = expected.get("audio_stem")
    artifact_stem = artifact_metadata.get("audio_stem")
    if expected_stem and artifact_stem and artifact_stem != expected_stem:
        raise DiarizationPolicyError(
            "Diarization artifact was trained on audio "
            f"'{artifact_stem}', not '{expected_stem}'. Retrain this meeting."
        )

    expected_fp = expected.get("audio_fingerprint") or {}
    artifact_fp = artifact_metadata.get("audio_fingerprint") or {}
    if not isinstance(expected_fp, Mapping) or not isinstance(artifact_fp, Mapping):
        return
    expected_hash = expected_fp.get("sha256_sample")
    artifact_hash = artifact_fp.get("sha256_sample")
    expected_size = expected_fp.get("size_bytes")
    artifact_size = artifact_fp.get("size_bytes")
    if expected_hash and artifact_hash and expected_hash != artifact_hash:
        raise DiarizationPolicyError(
            "Diarization artifact audio fingerprint does not match the current "
            "audio file. Retrain this meeting."
        )
    if (
        expected_size is not None
        and artifact_size is not None
        and int(expected_size) != int(artifact_size)
    ):
        raise DiarizationPolicyError(
            "Diarization artifact audio size does not match the current audio "
            "file. Retrain this meeting."
        )


def check_run_name_matches_audio(run_name: str | None, audio_stem: str) -> None:
    """If the MLflow run was named from an audio stem, it must be this file."""
    if not run_name or not audio_stem:
        return
    if not run_name.startswith(_RUN_NAME_PREFIX):
        return
    trained_stem = run_name[len(_RUN_NAME_PREFIX) :]
    if trained_stem and trained_stem != audio_stem:
        raise DiarizationPolicyError(
            f"MLflow run '{run_name}' was trained on audio '{trained_stem}', "
            f"not '{audio_stem}'. Retrain this meeting instead of reusing "
            "another meeting's model."
        )


def speaker_label_shares(labels: list[Any]) -> dict[str, float]:
    filtered = [str(label) for label in labels if label not in (None, "", -1, "-1")]
    if not filtered:
        return {}
    counts = Counter(filtered)
    total = sum(counts.values())
    return {label: count / total for label, count in counts.items()}


def evaluate_quality_gates(
    *,
    speaker_count: int,
    speaker_shares: Mapping[str, float] | None = None,
    previous_speaker_count: int | None = None,
    min_speakers: int = 2,
    max_speakers: int = 15,
    collapse_ratio: float = 0.5,
    max_dominant_share: float = 0.90,
) -> list[str]:
    """Return human-readable reasons why a clustering result is not acceptable."""
    reasons: list[str] = []
    if speaker_count < min_speakers:
        reasons.append(
            f"found {speaker_count} speaker(s); at least {min_speakers} are required"
        )
    if max_speakers and speaker_count > max_speakers:
        reasons.append(
            f"found {speaker_count} speakers, max_speakers={max_speakers}"
        )
    if (
        previous_speaker_count is not None
        and previous_speaker_count >= min_speakers
        and speaker_count < previous_speaker_count * collapse_ratio
    ):
        reasons.append(
            "speaker count collapsed from "
            f"{previous_speaker_count} to {speaker_count} relative to the last "
            "successful run of this meeting"
        )
    if speaker_shares:
        dominant_share = max(speaker_shares.values())
        if dominant_share > max_dominant_share:
            reasons.append(
                "one cluster dominates with "
                f"{dominant_share:.0%} of assignments "
                f"(limit {max_dominant_share:.0%})"
            )
    return reasons


def raise_if_quality_gates_fail(
    *,
    run_id: str | None = None,
    **kwargs: Any,
) -> None:
    reasons = evaluate_quality_gates(**kwargs)
    if reasons:
        raise DiarizationPolicyError(
            "Unstable diarization: " + "; ".join(reasons) + ".",
            run_id=run_id,
        )
