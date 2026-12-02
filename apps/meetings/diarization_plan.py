"""Resolve meeting-scoped diarization mode and MLflow run for the web ASR path."""

from __future__ import annotations

from dataclasses import dataclass

from apps.diarization.models import DiarizationRun
from src.transcriber.diarization_policy import DiarizationPolicyError


@dataclass(frozen=True)
class MeetingDiarizationPlan:
    enabled: bool
    mode: str | None
    run_id: str | None
    meeting_id: str | None
    previous_speaker_count: int | None
    reason: str


def _is_failed_run(run: DiarizationRun) -> bool:
    params = run.params if isinstance(run.params, dict) else {}
    training = run.training_metadata if isinstance(run.training_metadata, dict) else {}
    status = params.get("status") or training.get("status")
    return status == "failed"


def iter_meeting_run_ids(meeting) -> list[str]:
    """Return successful MLflow run ids stored for this meeting only."""
    owned: list[str] = []
    for run in DiarizationRun.objects.filter(meeting=meeting).exclude(mlflow_run_id=""):
        if _is_failed_run(run):
            continue
        if run.mlflow_run_id:
            owned.append(run.mlflow_run_id)
    return owned


def last_successful_diarization_run(meeting) -> DiarizationRun | None:
    """Return the stored run for this meeting if it completed successfully.

    Reimport deletes prior ``DiarizationRun`` rows, so a meeting typically has
    zero or one row. Failed payloads are skipped so infer cannot reuse them.
    """
    for run in DiarizationRun.objects.filter(meeting=meeting).exclude(mlflow_run_id=""):
        if _is_failed_run(run):
            continue
        return run
    return None


def resolve_meeting_diarization_plan(
    meeting,
    *,
    enable_diarization: bool,
    requested_mode: str | None = None,
    requested_run_id: str | None = None,
) -> MeetingDiarizationPlan:
    """Choose train vs infer for a meeting without looking at other meetings' runs.

    New / re-transcribed meetings default to ``train``. ``infer`` is allowed only
    with an MLflow run that already belongs to this meeting.
    """
    meeting_id = str(meeting.id)
    if not enable_diarization:
        return MeetingDiarizationPlan(
            enabled=False,
            mode=None,
            run_id=None,
            meeting_id=meeting_id,
            previous_speaker_count=None,
            reason="diarization_disabled",
        )

    last_run = last_successful_diarization_run(meeting)
    previous_speaker_count = last_run.speaker_count if last_run is not None else None
    mode = (requested_mode or "train").strip().lower()
    if mode not in {"train", "infer"}:
        raise DiarizationPolicyError("Diarization mode must be 'train' or 'infer'.")

    if mode == "train":
        return MeetingDiarizationPlan(
            enabled=True,
            mode="train",
            run_id=None,
            meeting_id=meeting_id,
            previous_speaker_count=previous_speaker_count,
            reason="train_new_or_retranscribe",
        )

    owned_run_ids = set(iter_meeting_run_ids(meeting))
    run_id = (requested_run_id or "").strip()
    if not run_id and last_run is not None:
        run_id = (last_run.mlflow_run_id or "").strip()
    if not run_id:
        raise DiarizationPolicyError(
            "Diarization infer requires an explicit MLflow run_id from this "
            "meeting. No successful run is stored yet; use mode=train."
        )
    if run_id not in owned_run_ids:
        raise DiarizationPolicyError(
            f"MLflow run {run_id} does not belong to meeting {meeting_id}. "
            "Cross-meeting infer is forbidden; retrain this meeting."
        )
    return MeetingDiarizationPlan(
        enabled=True,
        mode="infer",
        run_id=run_id,
        meeting_id=meeting_id,
        previous_speaker_count=previous_speaker_count,
        reason="infer_same_meeting_run",
    )
