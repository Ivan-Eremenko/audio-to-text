"""Focused tests for the shared transcript import service."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.analysis.models import EntityCategory, EntityMention, MeetingAnalysisState
from apps.diarization.models import (
    DiarizationRun,
    SpeakerTurn,
    SpeakerTurnSegment,
    TranscriptSegment,
)
from apps.meetings.importers import (
    TranscriptReimportBlockedError,
    import_transcript,
    import_transcript_file,
    import_transcript_into_meeting,
    load_transcript_payload_from_path,
    normalize_transcript_payload,
)
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project

SAMPLE_PATH = Path("tests/fixtures/samples/Demo_meeting.json")


def _graph_counts(meeting: Meeting) -> dict[str, int]:
    return {
        "speakers": Speaker.objects.filter(project=meeting.project).count(),
        "meeting_speakers": MeetingSpeaker.objects.filter(meeting=meeting).count(),
        "diarization_runs": DiarizationRun.objects.filter(meeting=meeting).count(),
        "segments": TranscriptSegment.objects.filter(meeting=meeting).count(),
        "turns": SpeakerTurn.objects.filter(meeting=meeting).count(),
        "turn_segments": SpeakerTurnSegment.objects.filter(
            speaker_turn__meeting=meeting
        ).count(),
    }


def _meeting_core_fields(meeting: Meeting) -> dict[str, object]:
    return {
        "title": meeting.title,
        "sample_id": meeting.sample_id,
        "duration_s": meeting.duration_s,
        "language": meeting.language,
        "transcript_json_path": meeting.transcript_json_path,
        "audio_file_path": meeting.audio_file_path,
        "asr_model": meeting.asr_model,
        "pipeline_metadata": meeting.pipeline_metadata,
    }


@pytest.mark.django_db
def test_service_import_creates_meeting_graph() -> None:
    result = import_transcript_file(
        SAMPLE_PATH,
        project_name="Service Import Project",
    )

    meeting = result.meeting
    assert result.created is True
    assert meeting.title == "Demo_meeting"
    assert meeting.sample_id == "demo_meeting"
    assert result.segments_created > 0
    assert result.turns_created > 0
    assert result.speakers_created > 0
    assert result.diarization_run.meeting_id == meeting.id

    counts = _graph_counts(meeting)
    assert counts["meeting_speakers"] > 0
    assert counts["diarization_runs"] == 1
    assert counts["segments"] == result.segments_created
    assert counts["turns"] == result.turns_created
    assert counts["turn_segments"] > 0


@pytest.mark.django_db
def test_service_sets_analysis_state_pending_and_clears_errors() -> None:
    result = import_transcript_file(
        SAMPLE_PATH,
        project_name="Service Pending Project",
    )
    state = result.meeting.analysis_state
    assert state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    assert state.error_code == ""
    assert state.error_message == ""
    assert state.metadata.get("reset_reason") == "transcript_import"
    assert state.metadata.get("last_transcript_import_at")

    state.ner_status = MeetingAnalysisState.NerStatus.ERROR
    state.error_code = "Boom"
    state.error_message = "previous failure"
    state.save(update_fields=["ner_status", "error_code", "error_message", "updated_at"])

    rerun = import_transcript_file(
        SAMPLE_PATH,
        project_name="Service Pending Project",
    )
    state.refresh_from_db()
    assert rerun.created is False
    assert state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    assert state.error_code == ""
    assert state.error_message == ""


@pytest.mark.django_db
def test_service_import_is_idempotent_without_active_mentions() -> None:
    first = import_transcript_file(
        SAMPLE_PATH,
        project_name="Service Idempotent Project",
    )
    first_counts = _graph_counts(first.meeting)

    second = import_transcript_file(
        SAMPLE_PATH,
        project_name="Service Idempotent Project",
    )
    assert second.created is False
    assert Meeting.objects.filter(project=first.project).count() == 1
    assert _graph_counts(second.meeting) == first_counts


@pytest.mark.django_db
def test_service_rejects_reimport_with_active_mentions_without_force() -> None:
    result = import_transcript_file(
        SAMPLE_PATH,
        project_name="Service Blocked Project",
    )
    meeting = result.meeting
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )

    with pytest.raises(TranscriptReimportBlockedError, match="Transcript re-import"):
        import_transcript_file(
            SAMPLE_PATH,
            project_name="Service Blocked Project",
        )


@pytest.mark.django_db
def test_service_force_reimport_marks_mentions_stale_and_rebuilds() -> None:
    result = import_transcript_file(
        SAMPLE_PATH,
        project_name="Service Force Project",
    )
    meeting = result.meeting
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    assert turn is not None
    mention = EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
        adjudication_status=EntityMention.AdjudicationStatus.DRAFT,
    )
    old_run_id = DiarizationRun.objects.get(meeting=meeting).id
    old_segment_ids = set(
        TranscriptSegment.objects.filter(meeting=meeting).values_list("id", flat=True)
    )

    forced = import_transcript_file(
        SAMPLE_PATH,
        project_name="Service Force Project",
        force=True,
    )
    assert forced.created is False

    mention.refresh_from_db()
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.REJECTED
    assert mention.needs_human_review is False
    assert mention.raw_payload.get("reimport_stale") is True

    meeting.refresh_from_db()
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
    assert not DiarizationRun.objects.filter(id=old_run_id).exists()
    assert DiarizationRun.objects.filter(meeting=meeting).count() == 1
    new_segment_ids = set(
        TranscriptSegment.objects.filter(meeting=meeting).values_list("id", flat=True)
    )
    assert new_segment_ids
    assert old_segment_ids.isdisjoint(new_segment_ids)


@pytest.mark.django_db
def test_import_transcript_accepts_existing_project() -> None:
    project = Project.objects.create(name="Preselected Project")
    payload = load_transcript_payload_from_path(SAMPLE_PATH)
    transcript = normalize_transcript_payload(payload)

    result = import_transcript(
        transcript,
        project=project,
        source_path=str(SAMPLE_PATH),
    )

    assert result.project.id == project.id
    assert result.meeting.project_id == project.id
    assert Project.objects.filter(name="Preselected Project").count() == 1


@pytest.mark.django_db
def test_cli_delegates_to_service_and_preserves_success() -> None:
    stdout = StringIO()
    call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        project="CLI Wrapper Project",
        stdout=stdout,
    )
    meeting = Meeting.objects.get(
        project__name="CLI Wrapper Project",
        sample_id="demo_meeting",
    )
    assert "Successfully imported transcript" in stdout.getvalue()
    assert meeting.title == "Demo_meeting"
    assert _graph_counts(meeting)["turns"] > 0


@pytest.mark.django_db
def test_cli_maps_blocked_reimport_to_command_error() -> None:
    call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        project="CLI Blocked Project",
        stdout=StringIO(),
    )
    meeting = Meeting.objects.get(sample_id="demo_meeting")
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )

    with pytest.raises(CommandError, match="Transcript re-import would detach"):
        call_command(
            "import_transcript_json",
            str(SAMPLE_PATH),
            project="CLI Blocked Project",
            stdout=StringIO(),
        )


@pytest.mark.django_db
def test_cli_and_service_imports_are_equivalent() -> None:
    """Drift guard: CLI wrapper and service produce the same meeting graph."""
    call_command(
        "import_transcript_json",
        str(SAMPLE_PATH),
        project="Drift CLI Project",
        stdout=StringIO(),
    )
    cli_meeting = Meeting.objects.get(
        project__name="Drift CLI Project",
        sample_id="demo_meeting",
    )

    service_result = import_transcript_file(
        SAMPLE_PATH,
        project_name="Drift Service Project",
    )
    service_meeting = service_result.meeting

    assert _meeting_core_fields(cli_meeting) == _meeting_core_fields(service_meeting)
    assert _graph_counts(cli_meeting) == _graph_counts(service_meeting)
    assert service_result.segments_created == _graph_counts(service_meeting)["segments"]
    assert service_result.turns_created == _graph_counts(service_meeting)["turns"]


@pytest.mark.django_db
def test_import_into_stub_meeting_preserves_audio_path() -> None:
    project = Project.objects.create(name="Stub Bind Project")
    stub = Meeting.objects.create(
        project=project,
        title="Audio Stub Meeting",
        sample_id="audio_stub",
        audio_file_path="/tmp/media/meetings/stub/audio.wav",
        pipeline_metadata={"enable_diarization": True},
    )
    payload = load_transcript_payload_from_path(SAMPLE_PATH)
    # Ensure metadata does not overwrite stub audio with another path.
    payload.pop("audio_file", None)
    transcript = normalize_transcript_payload(payload)

    result = import_transcript_into_meeting(
        stub,
        transcript,
        source_path="/tmp/out/transcript.json",
    )

    assert result.meeting.id == stub.id
    assert result.created is True
    stub.refresh_from_db()
    assert stub.audio_file_path == "/tmp/media/meetings/stub/audio.wav"
    assert stub.transcript_json_path == "/tmp/out/transcript.json"
    assert _graph_counts(stub)["segments"] > 0
    assert stub.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING


@pytest.mark.django_db
def test_import_into_meeting_force_reimport_policy() -> None:
    project = Project.objects.create(name="Force Bind Project")
    payload = load_transcript_payload_from_path(SAMPLE_PATH)
    transcript = normalize_transcript_payload(payload)
    first = import_transcript(
        transcript,
        project=project,
        meeting_title="Force Bind Meeting",
        sample_id="force_bind",
        source_path=str(SAMPLE_PATH),
    )
    meeting = first.meeting
    turn = SpeakerTurn.objects.filter(meeting=meeting).first()
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="review data",
        normalized_text="review data",
        category=EntityCategory.DOCUMENT,
        needs_human_review=True,
    )

    with pytest.raises(TranscriptReimportBlockedError):
        import_transcript_into_meeting(meeting, transcript, force=False)

    forced = import_transcript_into_meeting(meeting, transcript, force=True)
    assert forced.meeting.id == meeting.id
    assert forced.created is False
    mention = EntityMention.objects.filter(meeting=meeting).first()
    assert mention is not None
    assert mention.adjudication_status == EntityMention.AdjudicationStatus.REJECTED
    assert meeting.analysis_state.ner_status == MeetingAnalysisState.NerStatus.PENDING
