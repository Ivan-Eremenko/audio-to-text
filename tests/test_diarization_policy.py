"""Unit tests for meeting-scoped diarization policy (no SpeechBrain)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.transcriber.diarization_policy import (
    DiarizationPolicyError,
    build_artifact_provenance,
    check_artifact_provenance,
    check_run_name_matches_audio,
    compute_audio_fingerprint,
    evaluate_quality_gates,
    raise_if_quality_gates_fail,
    require_explicit_infer_run_id,
    speaker_label_shares,
    validate_diarization_cli_args,
)


def test_infer_without_run_id_is_forbidden() -> None:
    with pytest.raises(DiarizationPolicyError, match="explicit"):
        require_explicit_infer_run_id(None)
    with pytest.raises(DiarizationPolicyError, match="explicit"):
        require_explicit_infer_run_id("  ")
    assert require_explicit_infer_run_id("c95b50eb00d34a20b1e4df8b78b90179") == (
        "c95b50eb00d34a20b1e4df8b78b90179"
    )


def test_foreign_perfect_confidence_does_not_select_a_run() -> None:
    """gmm_confidence_mean of another meeting must not be consulted."""
    with pytest.raises(DiarizationPolicyError, match="explicit"):
        require_explicit_infer_run_id(None)


def test_purchase_collapse_7_to_2_fails_quality_gate() -> None:
    reasons = evaluate_quality_gates(
        speaker_count=2,
        previous_speaker_count=7,
        speaker_shares={"Speaker_1": 0.62, "Speaker_2": 0.38},
    )
    assert any("collapsed from 7 to 2" in reason for reason in reasons)


def test_dominant_cluster_fails_quality_gate() -> None:
    reasons = evaluate_quality_gates(
        speaker_count=2,
        speaker_shares={"Speaker_1": 0.96, "Speaker_2": 0.04},
    )
    assert any("dominates" in reason for reason in reasons)


def test_seven_speakers_pass_quality_gate() -> None:
    shares = {f"Speaker_{idx}": 1 / 7 for idx in range(1, 8)}
    assert evaluate_quality_gates(
        speaker_count=7,
        previous_speaker_count=7,
        speaker_shares=shares,
    ) == []


def test_provenance_rejects_other_meeting_audio(tmp_path: Path) -> None:
    purchase = tmp_path / "Purchase_meeting.wav"
    genbi = tmp_path / "GenBI_020426.wav"
    purchase.write_bytes(b"RIFF" + b"P" * 200)
    genbi.write_bytes(b"RIFF" + b"G" * 200)
    expected = build_artifact_provenance(
        audio_fingerprint=compute_audio_fingerprint(purchase),
        speechbrain_model_id="speechbrain/spkrec-ecapa-voxceleb",
        embedding_dim=192,
        meeting_id="purchase-id",
    )
    foreign = build_artifact_provenance(
        audio_fingerprint=compute_audio_fingerprint(genbi),
        speechbrain_model_id="speechbrain/spkrec-ecapa-voxceleb",
        embedding_dim=192,
        meeting_id="genbi-id",
    )
    with pytest.raises(DiarizationPolicyError, match="another meeting"):
        check_artifact_provenance(artifact_metadata=foreign, expected=expected)
    with pytest.raises(DiarizationPolicyError, match="fingerprint"):
        check_artifact_provenance(
            artifact_metadata={**foreign, "meeting_id": None, "audio_stem": None},
            expected=expected,
        )


def test_old_artifact_without_fingerprint_is_allowed() -> None:
    expected = {
        "speechbrain_model_id": "speechbrain/spkrec-ecapa-voxceleb",
        "embedding_dim": 192,
        "meeting_id": "purchase-id",
        "audio_stem": "Purchase_meeting",
        "audio_fingerprint": {"sha256_sample": "abc", "size_bytes": 10},
    }
    check_artifact_provenance(
        artifact_metadata={
            "speechbrain_model_id": "speechbrain/spkrec-ecapa-voxceleb",
            "embedding_dim": 192,
        },
        expected=expected,
    )


def test_run_name_rejects_other_meeting_audio() -> None:
    with pytest.raises(DiarizationPolicyError, match="GenBI_020426"):
        check_run_name_matches_audio(
            "speaker_diarization_GenBI_020426",
            "Purchase_meeting",
        )
    check_run_name_matches_audio(
        "speaker_diarization_Purchase_meeting",
        "Purchase_meeting",
    )


def test_speaker_label_shares_ignore_noise() -> None:
    shares = speaker_label_shares(["A", "A", "B", -1, None, ""])
    assert shares["A"] == pytest.approx(2 / 3)
    assert shares["B"] == pytest.approx(1 / 3)


def test_mlflow_resolver_requires_explicit_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("librosa")
    pytest.importorskip("hdbscan")
    monkeypatch.setattr(
        "src.transcriber.diarizer.setup_mlflow_experiment",
        lambda *args, **kwargs: None,
    )
    from src.transcriber.diarizer import MLflowRunResolver

    resolver = MLflowRunResolver(
        {
            "experiment_name": "speaker_diarization_stage3",
            "tracking_uri": "sqlite:///:memory:",
            "explicit_run_id": None,
        }
    )
    with pytest.raises(DiarizationPolicyError, match="explicit"):
        resolver.resolve_run_id(None)
    assert resolver.resolve_run_id("owned-run") == "owned-run"


def test_cli_infer_without_run_id_is_forbidden() -> None:
    with pytest.raises(DiarizationPolicyError, match="explicit"):
        validate_diarization_cli_args(mode="infer", run_id=None)
    validate_diarization_cli_args(mode="train", run_id=None)
    validate_diarization_cli_args(mode="infer", run_id="owned-run")


def test_cli_global_best_selection_is_disabled() -> None:
    with pytest.raises(DiarizationPolicyError, match="disabled"):
        validate_diarization_cli_args(
            mode="infer",
            run_id="owned-run",
            selection_mode="best",
        )


def test_config_defaults_forbid_cross_meeting_selection() -> None:
    from src.config import DIARIZATION_CONFIG, MLFLOW_CONFIG

    assert DIARIZATION_CONFIG["mode"] == "train"
    assert MLFLOW_CONFIG["selection_mode"] == "explicit"


def test_quality_gate_attaches_run_id() -> None:
    with pytest.raises(DiarizationPolicyError) as exc_info:
        raise_if_quality_gates_fail(
            speaker_count=2,
            previous_speaker_count=7,
            run_id="purchase-run",
        )
    assert exc_info.value.run_id == "purchase-run"
    assert "collapsed from 7 to 2" in str(exc_info.value)
