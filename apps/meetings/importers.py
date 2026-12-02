"""Shared transcript JSON / Telemost import services for CLI and web callers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

from django.conf import settings
from django.db import transaction
from django.utils.translation import gettext as _

from apps.analysis.models import EntityMention
from apps.analysis.services import mark_ner_pending_for_transcript_import
from apps.diarization.audio_samples import replace_audio_samples
from apps.diarization.models import (
    DiarizationRun,
    SpeakerTurn,
    SpeakerTurnSegment,
    TranscriptSegment,
)
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.meetings.utils import normalize_sample_id
from apps.projects.models import Project
from src.contracts.transcript import MeetingTranscript
from src.datasets.turns import build_speaker_turns


class TranscriptImportError(Exception):
    """Domain error for transcript import (CLI → CommandError; web → form errors)."""


class TranscriptReimportBlockedError(TranscriptImportError):
    """Raised when reimport would detach active mention review data without force."""

    def __init__(self, meeting_title: str):
        self.meeting_title = meeting_title
        super().__init__(
            _(
                "Transcript re-import would detach existing mention review data. "
                "Reject/supersede mentions first or rerun with --force."
            )
        )


@dataclass(frozen=True)
class TranscriptImportResult:
    meeting: Meeting
    project: Project
    created: bool
    segments_created: int
    turns_created: int
    speakers_created: int
    diarization_run: DiarizationRun


def speaker_type_for_label(local_label: str) -> str:
    """Map Telemost / diarization labels to Speaker.speaker_type."""
    stripped = (local_label or "").strip()
    if not stripped or stripped.lower().startswith("unknown"):
        return "unknown"
    return "human"


def save_telemost_txt_artifact(meeting: Meeting, text: str) -> str:
    """Write Telemost TXT under MEDIA_ROOT and return the absolute path string."""
    meeting_dir = Path(settings.MEDIA_ROOT) / "meetings" / str(meeting.id)
    meeting_dir.mkdir(parents=True, exist_ok=True)
    dest_path = meeting_dir / "telemost.txt"
    dest_path.write_text(text, encoding="utf-8")
    return str(dest_path.resolve())


def _meeting_date_from_transcript(transcript: MeetingTranscript) -> date | None:
    raw = transcript.metadata.get("meeting_date")
    if not raw:
        return None
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    if isinstance(raw, datetime):
        return raw.date()
    try:
        return date.fromisoformat(str(raw))
    except ValueError:
        return None


def load_transcript_payload_from_path(path: str | Path) -> dict[str, Any]:
    """Read and parse a transcript JSON file into a raw payload dict."""
    json_path = Path(path)
    if not json_path.exists():
        raise TranscriptImportError(f"File {json_path} does not exist")
    try:
        with json_path.open(encoding="utf-8") as handle:
            return json.load(handle)
    except json.JSONDecodeError as exc:
        raise TranscriptImportError(f"Failed to parse JSON: {exc}") from exc


def normalize_transcript_payload(payload: dict[str, Any]) -> MeetingTranscript:
    """Normalize a raw transcript payload via the canonical contract."""
    try:
        return MeetingTranscript.from_pipeline_output(payload)
    except Exception as exc:
        raise TranscriptImportError(
            f"Failed to normalize transcript via contract: {exc}"
        ) from exc


def import_transcript(
    transcript: MeetingTranscript,
    *,
    project: Project | None = None,
    meeting: Meeting | None = None,
    meeting_title: str | None = None,
    sample_id: str | None = None,
    source_path: str = "",
    telemost_text: str | None = None,
    force: bool = False,
) -> TranscriptImportResult:
    """
    Import a normalized transcript into the meeting graph.

    Identity modes:
    - ``meeting=`` bind: write into an existing Meeting (e.g. audio stub).
      ``project`` is optional; if given it must match ``meeting.project``.
    - Legacy: ``meeting`` is None → ``project`` required; get_or_create by
      ``(project, title)``.
    """
    if meeting is not None:
        if project is not None and project.pk != meeting.project_id:
            raise TranscriptImportError(
                "project does not match the bound meeting's project."
            )
        project = meeting.project
        resolved_title = meeting.title
    else:
        if project is None:
            raise TranscriptImportError(
                "project is required when meeting is not provided."
            )
        resolved_title = meeting_title or transcript.transcript_id

    canonical_sample_id = normalize_sample_id(
        sample_id or transcript.transcript_id or resolved_title
    )

    parsed_meeting_date = _meeting_date_from_transcript(transcript)

    with transaction.atomic():
        meeting_defaults = {
            "sample_id": canonical_sample_id,
            "duration_s": transcript.duration_sec,
            "language": transcript.language or "ru",
            "transcript_json_path": source_path,
            "audio_file_path": transcript.metadata.get("audio_file", "") or "",
            "asr_model": transcript.metadata.get("model", "") or "",
            "pipeline_metadata": transcript.metadata,
        }
        if parsed_meeting_date is not None:
            meeting_defaults["meeting_date"] = parsed_meeting_date

        if meeting is not None:
            # First fill into a stub counts as created for messaging.
            created = not TranscriptSegment.objects.filter(meeting=meeting).exists()
            existing_audio = meeting.audio_file_path or ""
            if not meeting_defaults["audio_file_path"] and existing_audio:
                meeting_defaults["audio_file_path"] = existing_audio
            if parsed_meeting_date is not None and meeting.meeting_date:
                # Preserve an existing meeting_date on bound meetings.
                meeting_defaults.pop("meeting_date", None)

            blocking_mentions = EntityMention.objects.filter(
                meeting=meeting,
            ).exclude(
                adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
            )
            if blocking_mentions.exists() and not force:
                raise TranscriptReimportBlockedError(resolved_title)
            if force:
                stale_payload = {"reimport_stale": True}
                for mention in blocking_mentions:
                    mention.adjudication_status = (
                        EntityMention.AdjudicationStatus.REJECTED
                    )
                    mention.needs_human_review = False
                    mention.raw_payload = {
                        **(mention.raw_payload or {}),
                        **stale_payload,
                    }
                    mention.save(
                        update_fields=[
                            "adjudication_status",
                            "needs_human_review",
                            "raw_payload",
                            "updated_at",
                        ]
                    )
            SpeakerTurn.objects.filter(meeting=meeting).delete()
            TranscriptSegment.objects.filter(meeting=meeting).delete()
            DiarizationRun.objects.filter(meeting=meeting).delete()
            for field, value in meeting_defaults.items():
                setattr(meeting, field, value)
            meeting.save(update_fields=list(meeting_defaults))
        else:
            meeting, created = Meeting.objects.get_or_create(
                project=project,
                title=resolved_title,
                defaults=meeting_defaults,
            )

            if not created:
                existing_audio = meeting.audio_file_path or ""
                if not meeting_defaults["audio_file_path"] and existing_audio:
                    meeting_defaults["audio_file_path"] = existing_audio
                if parsed_meeting_date is not None and meeting.meeting_date:
                    meeting_defaults.pop("meeting_date", None)

                blocking_mentions = EntityMention.objects.filter(
                    meeting=meeting,
                ).exclude(
                    adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
                )
                if blocking_mentions.exists() and not force:
                    raise TranscriptReimportBlockedError(resolved_title)
                if force:
                    stale_payload = {"reimport_stale": True}
                    for mention in blocking_mentions:
                        mention.adjudication_status = (
                            EntityMention.AdjudicationStatus.REJECTED
                        )
                        mention.needs_human_review = False
                        mention.raw_payload = {
                            **(mention.raw_payload or {}),
                            **stale_payload,
                        }
                        mention.save(
                            update_fields=[
                                "adjudication_status",
                                "needs_human_review",
                                "raw_payload",
                                "updated_at",
                            ]
                        )
                SpeakerTurn.objects.filter(meeting=meeting).delete()
                TranscriptSegment.objects.filter(meeting=meeting).delete()
                DiarizationRun.objects.filter(meeting=meeting).delete()
                for field, value in meeting_defaults.items():
                    setattr(meeting, field, value)
                meeting.save(update_fields=list(meeting_defaults))

        if telemost_text is not None:
            telemost_path = save_telemost_txt_artifact(meeting, telemost_text)
            meeting.telemost_txt_path = telemost_path
            meeting.save(update_fields=["telemost_txt_path"])

        mark_ner_pending_for_transcript_import(
            meeting,
            reason="transcript_import",
        )

        diarization_info = transcript.diarization
        diarization_run = DiarizationRun.objects.create(
            meeting=meeting,
            mlflow_run_id=(
                (diarization_info.diarization_run_id if diarization_info else "")
                or ""
            ),
            mode=(
                diarization_info.metadata.get("mode", "asr_only")
                if diarization_info
                else "asr_only"
            ),
            speaker_count=(
                diarization_info.speaker_count if diarization_info else None
            ),
            train_windows_count=(
                diarization_info.metadata.get("train_windows_count")
                if diarization_info
                else None
            ),
            params=diarization_info.metadata if diarization_info else {},
            metrics=(
                diarization_info.metadata.get("metrics", {})
                if diarization_info
                else {}
            ),
            training_metadata=(
                {
                    key: diarization_info.metadata[key]
                    for key in ("training_metadata", "provenance", "status")
                    if key in diarization_info.metadata
                }
                if diarization_info
                else {}
            ),
        )

        speaker_map: dict[str, MeetingSpeaker] = {}
        speakers_created = 0
        segment_db_map: dict[str, TranscriptSegment] = {}

        for seg_contract in transcript.segments:
            local_label = seg_contract.speaker_label or "Unknown"

            if local_label not in speaker_map:
                speaker, speaker_was_created = Speaker.objects.get_or_create(
                    project=project,
                    display_name=local_label,
                    defaults={
                        "speaker_type": speaker_type_for_label(local_label),
                    },
                )
                if speaker_was_created:
                    speakers_created += 1
                ms, _ = MeetingSpeaker.objects.get_or_create(
                    meeting=meeting,
                    local_label=local_label,
                    defaults={"speaker": speaker},
                )
                speaker_map[local_label] = ms

            ms = speaker_map[local_label]
            ts = TranscriptSegment.objects.create(
                meeting=meeting,
                meeting_speaker=ms,
                source_segment_id=seg_contract.segment_id,
                start_s=seg_contract.start_time,
                end_s=seg_contract.end_time,
                text=seg_contract.text,
                prob=seg_contract.metadata.get("prob"),
                prob_second=seg_contract.metadata.get("prob_second"),
                speaker_second=seg_contract.metadata.get("speaker_second") or "",
                was_hdbscan_noise=seg_contract.metadata.get(
                    "was_hdbscan_noise", False
                ),
                rtf=transcript.metadata.get("rtf"),
                raw_payload=seg_contract.metadata,
            )
            segment_db_map[seg_contract.segment_id] = ts

        segments_created = len(segment_db_map)
        turns = build_speaker_turns(transcript, sample_id=meeting.sample_id)
        turns_created = 0
        for turn_contract in turns:
            local_label = turn_contract.speaker_label or "Unknown"
            ms = speaker_map.get(local_label)

            turn_db = SpeakerTurn.objects.create(
                meeting=meeting,
                meeting_speaker=ms,
                source_turn_id=turn_contract.turn_id,
                start_s=turn_contract.start_time,
                end_s=turn_contract.end_time,
                text=turn_contract.text,
                confidence=turn_contract.confidence,
            )
            turns_created += 1

            for seg_ref in turn_contract.segments:
                ts = segment_db_map.get(seg_ref.segment_id)
                if ts:
                    SpeakerTurnSegment.objects.create(
                        speaker_turn=turn_db,
                        transcript_segment=ts,
                        position=seg_ref.position,
                    )

        replace_audio_samples(meeting)

        if turns_created > 0:
            meeting_id = meeting.pk

            def _enqueue_meeting_context() -> None:
                from apps.analysis.meeting_context_jobs import (
                    maybe_auto_enqueue_meeting_context,
                )
                from apps.meetings.models import Meeting as MeetingModel

                bound = MeetingModel.objects.filter(pk=meeting_id).first()
                if bound is not None:
                    maybe_auto_enqueue_meeting_context(
                        bound, reason="transcript_import"
                    )

            transaction.on_commit(_enqueue_meeting_context)

        return TranscriptImportResult(
            meeting=meeting,
            project=project,
            created=created,
            segments_created=segments_created,
            turns_created=turns_created,
            speakers_created=speakers_created,
            diarization_run=diarization_run,
        )


def import_transcript_into_meeting(
    meeting: Meeting,
    transcript: MeetingTranscript,
    *,
    source_path: str = "",
    sample_id: str | None = None,
    force: bool = False,
) -> TranscriptImportResult:
    """Import a transcript into an existing Meeting (audio stub / re-ASR)."""
    return import_transcript(
        transcript,
        meeting=meeting,
        sample_id=sample_id,
        source_path=source_path,
        force=force,
    )


def import_transcript_file(
    path: str | Path,
    *,
    project_name: str,
    meeting_title: str | None = None,
    sample_id: str | None = None,
    force: bool = False,
) -> TranscriptImportResult:
    """
    CLI-friendly wrapper: load JSON from disk, normalize, get_or_create Project.

    Preserves historical management-command semantics where a project is created
    by name when missing. Web callers should prefer import_transcript() with an
    already-selected Project instead.
    """
    payload = load_transcript_payload_from_path(path)
    transcript = normalize_transcript_payload(payload)
    project, _ = Project.objects.get_or_create(name=project_name)
    return import_transcript(
        transcript,
        project=project,
        meeting_title=meeting_title,
        sample_id=sample_id,
        source_path=str(path),
        force=force,
    )
