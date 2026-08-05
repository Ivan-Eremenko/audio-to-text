"""Synchronous NER runner / prediction-import boundary for CLI and future web."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from django.db import transaction

from apps.analysis.models import (
    EntityDictionary,
    EntityMention,
    EntityMentionEvent,
    MeetingAnalysisState,
)
from apps.analysis.services import (
    get_or_create_analysis_state,
    mark_ner_failed,
    start_ner_run,
    supersede_active_non_gold_mentions,
    finish_ner_run,
)
from apps.analysis.utils import normalize_import_category
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting
from apps.meetings.utils import normalize_sample_id


class NerRunError(Exception):
    """Domain error for the NER runner / prediction-import boundary."""


class NerRunAlreadyRunningError(NerRunError):
    """Raised when a synchronous NER run is requested while status is already running."""


@dataclass(frozen=True)
class MeetingResolveResult:
    meeting: Meeting
    match_method: str


@dataclass(frozen=True)
class NerRunResult:
    meeting: Meeting
    mentions_created: int
    turns_matched: int
    rows_read: int
    rows_with_turn_id: int
    pipeline_version: str
    model_id: str
    warnings: tuple[str, ...] = ()


def load_ner_predictions_from_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read NER prediction rows from a JSONL file."""
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        raise NerRunError(f"File {jsonl_path} does not exist")

    predictions: list[dict[str, Any]] = []
    try:
        with jsonl_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    predictions.append(json.loads(line))
    except json.JSONDecodeError as exc:
        raise NerRunError(f"Failed to parse JSONL: {exc}") from exc
    return predictions


def resolve_meeting_for_predictions(
    predictions: Sequence[dict[str, Any]],
    meeting_id: str | None = None,
) -> MeetingResolveResult:
    """
    Resolve the target meeting the same way CLI historically did:
    explicit meeting_id, then sample_id, then title / transcript path fallbacks.
    """
    if meeting_id:
        try:
            meeting = Meeting.objects.get(id=meeting_id)
        except Meeting.DoesNotExist as exc:
            raise NerRunError(f"Meeting with ID {meeting_id} not found") from exc
        return MeetingResolveResult(meeting=meeting, match_method="meeting_id")

    if not predictions:
        raise NerRunError("No meeting_id provided and no sample_id found in predictions")

    sample_id = predictions[0].get("sample_id")
    if not sample_id:
        raise NerRunError("No meeting_id provided and no sample_id found in predictions")

    canonical_sample_id = normalize_sample_id(sample_id)
    meeting = Meeting.objects.filter(sample_id=canonical_sample_id).first()
    if meeting:
        return MeetingResolveResult(meeting=meeting, match_method="sample_id")

    meeting = Meeting.objects.filter(title__icontains=sample_id).first()
    if meeting:
        return MeetingResolveResult(meeting=meeting, match_method="title_fallback")

    meeting = Meeting.objects.filter(transcript_json_path__icontains=sample_id).first()
    if meeting:
        return MeetingResolveResult(
            meeting=meeting,
            match_method="transcript_path_fallback",
        )

    raise NerRunError(f"Could not find meeting matching sample_id '{sample_id}'")


def run_ner_predictions_for_meeting(
    meeting: Meeting,
    predictions: Sequence[dict[str, Any]],
    *,
    pipeline_version: str,
    review_threshold: float = 0.7,
    allow_unknown_categories: bool = False,
    source: str = "pipeline",
    allow_running: bool = False,
) -> NerRunResult:
    """
    Persist NER predictions for a meeting using the shared state contract.

    Synchronous MVP boundary: no Celery/RQ and no NerRunJob.

    ``allow_running`` lets a live job runner mark MeetingAnalysisState as
    running before the slow LLM extraction, then persist without raising
    NerRunAlreadyRunningError.
    """
    state = get_or_create_analysis_state(meeting)
    if (
        state.ner_status == MeetingAnalysisState.NerStatus.RUNNING
        and not allow_running
    ):
        raise NerRunAlreadyRunningError(
            f"NER run already in progress for meeting '{meeting.title}' ({meeting.id})."
        )

    model_id = predictions[0].get("model_id", "") if predictions else ""
    if state.ner_status != MeetingAnalysisState.NerStatus.RUNNING:
        start_ner_run(
            meeting,
            pipeline_version=pipeline_version,
            model_id=model_id,
            review_threshold=review_threshold,
        )
    elif model_id and not (state.model_id or "").strip():
        state.model_id = model_id
        state.save(update_fields=["model_id", "updated_at"])

    warnings: list[str] = []
    mentions_created = 0
    turns_matched = 0
    rows_with_turn_id = 0

    try:
        with transaction.atomic():
            supersede_active_non_gold_mentions(
                meeting,
                pipeline_version=pipeline_version,
            )

            for pred in predictions:
                turn_id = pred.get("turn_id")
                if not turn_id:
                    continue
                rows_with_turn_id += 1

                try:
                    turn = SpeakerTurn.objects.get(
                        meeting=meeting,
                        source_turn_id=turn_id,
                    )
                except SpeakerTurn.DoesNotExist:
                    warnings.append(
                        f"SpeakerTurn {turn_id} not found in meeting {meeting.id}. Skipping."
                    )
                    continue
                turns_matched += 1

                try:
                    category = normalize_import_category(
                        pred.get("category"),
                        allow_unknown=allow_unknown_categories,
                    )
                except ValueError as exc:
                    raise NerRunError(str(exc)) from exc

                confidence = pred.get("confidence", 0.0)
                needs_review = (
                    pred.get("needs_human_review", False)
                    or confidence < review_threshold
                )
                canonical_hint = (
                    pred.get("canonical_name_hint")
                    or pred.get("canonical_name")
                    or ""
                )
                entity = _resolve_prediction_entity(
                    meeting,
                    pred,
                    category,
                    confidence,
                )

                mention = EntityMention.objects.create(
                    meeting=meeting,
                    meeting_speaker=turn.meeting_speaker,
                    speaker_turn=turn,
                    entity=entity,
                    start_s=pred.get("start_s", pred.get("start_time")),
                    end_s=pred.get("end_s", pred.get("end_time")),
                    mention_text=pred.get("mention_text", ""),
                    normalized_text=pred.get("normalized_name", ""),
                    category=category,
                    pipeline_version=pipeline_version,
                    model_id=pred.get("model_id", ""),
                    confidence=confidence,
                    needs_human_review=needs_review,
                    coref_resolved=pred.get("coref_resolved", False),
                    is_gold=False,
                    canonical_name_hint=canonical_hint,
                    context_evidence=pred.get("context_evidence") or "",
                    raw_payload=pred,
                )

                EntityMentionEvent.objects.create(
                    mention=mention,
                    event_type=EntityMentionEvent.EventType.CREATED_BY_MODEL,
                    source=source,
                    metadata={"prediction": pred},
                )
                mentions_created += 1

            if rows_with_turn_id and turns_matched == 0:
                raise NerRunError(
                    f"No SpeakerTurn rows matched {rows_with_turn_id} predicted turn_id values "
                    f"for meeting '{meeting.title}' (sample_id='{meeting.sample_id}')."
                )
            if mentions_created == 0:
                raise NerRunError(
                    f"No NER predictions were imported from {len(predictions)} input rows."
                )

            finish_ner_run(meeting, success=True)
    except Exception as exc:
        mark_ner_failed(meeting, exc)
        raise

    return NerRunResult(
        meeting=meeting,
        mentions_created=mentions_created,
        turns_matched=turns_matched,
        rows_read=len(predictions),
        rows_with_turn_id=rows_with_turn_id,
        pipeline_version=pipeline_version,
        model_id=model_id or "",
        warnings=tuple(warnings),
    )


def run_local_ner_for_meeting(
    meeting: Meeting,
    *,
    prediction_source: str | Path | Sequence[dict[str, Any]],
    pipeline_version: str,
    review_threshold: float = 0.7,
    allow_unknown_categories: bool = False,
    source: str = "pipeline",
) -> NerRunResult:
    """
    Top-level synchronous boundary for local NER prediction import.

    `prediction_source` may be a JSONL path or an in-memory list of prediction dicts.
    Real model execution remains a later Web ML MVP step; this function is the
    shared write-side entrypoint that a future web POST can call.
    """
    if isinstance(prediction_source, (str, Path)):
        predictions = load_ner_predictions_from_jsonl(prediction_source)
    else:
        predictions = list(prediction_source)

    if not predictions:
        raise NerRunError("No predictions found in source")

    return run_ner_predictions_for_meeting(
        meeting,
        predictions,
        pipeline_version=pipeline_version,
        review_threshold=review_threshold,
        allow_unknown_categories=allow_unknown_categories,
        source=source,
    )


def _resolve_prediction_entity(meeting, pred, category, confidence):
    canonical_name = (
        pred.get("canonical_name_hint")
        or pred.get("canonical_name")
        or pred.get("normalized_name")
        or pred.get("mention_text")
        or ""
    ).strip()
    if not canonical_name:
        return None

    aliases = [
        value
        for value in {
            pred.get("mention_text"),
            pred.get("normalized_name"),
            canonical_name,
        }
        if value
    ]
    entity, created = EntityDictionary.objects.get_or_create(
        project=meeting.project,
        canonical_name=canonical_name,
        category=category,
        defaults={
            "aliases": aliases,
            "confidence": confidence,
            "canonicalization_method": "llm_canonicalized",
            "source": "llm_draft",
            "taxonomy_version": "v0.1",
        },
    )
    if not created:
        merged_aliases = list(dict.fromkeys([*(entity.aliases or []), *aliases]))
        update_fields = []
        if merged_aliases != entity.aliases:
            entity.aliases = merged_aliases
            update_fields.append("aliases")
        if confidence is not None and entity.confidence is None:
            entity.confidence = confidence
            update_fields.append("confidence")
        if update_fields:
            entity.save(update_fields=update_fields)
    return entity
