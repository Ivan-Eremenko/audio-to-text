"""Tests for pipeline duration helpers and NER run history timing."""

from __future__ import annotations

from datetime import timedelta

import pytest
from django.utils import timezone

from apps.analysis.models import (
    EntityCategory,
    EntityMention,
    MeetingAnalysisState,
    NerRunHistory,
    NerRunJob,
)
from apps.analysis.services import (
    list_ner_run_history,
    record_ner_run_timing,
    supersede_active_non_gold_mentions,
)
from apps.diarization.models import SpeakerTurn
from apps.meetings.asr_ui import annotate_meeting_asr_actions
from apps.meetings.formatting import (
    format_duration_label,
    format_rtf_label,
    wall_clock_duration_sec,
)
from apps.meetings.models import AsrRunJob, Meeting
from apps.projects.models import Project
from django.contrib.auth import get_user_model


def test_format_duration_label_seconds_and_minutes() -> None:
    assert format_duration_label(12.34) == "12.3s"
    assert format_duration_label(65) == "1m 05s"
    assert format_duration_label(None) == ""
    assert format_duration_label("bad") == ""


def test_format_rtf_label() -> None:
    assert format_rtf_label(0.049) == "RTF 0.049"
    assert format_rtf_label(0.1) == "RTF 0.1"
    assert format_rtf_label(None) == ""
    assert format_rtf_label("bad") == ""


def test_wall_clock_duration_sec() -> None:
    started = timezone.now()
    completed = started + timedelta(seconds=2.5)
    assert wall_clock_duration_sec(started, completed) == 2.5
    assert wall_clock_duration_sec(None, completed) is None


@pytest.mark.django_db
def test_list_ner_run_history_includes_active_and_superseded_duration() -> None:
    project = Project.objects.create(name="Duration History")
    meeting = Meeting.objects.create(project=project, title="Timed NER")
    turn = SpeakerTurn.objects.create(
        meeting=meeting,
        source_turn_id="t1",
        start_s=0,
        end_s=1,
        text="CRM",
    )
    state = MeetingAnalysisState.objects.create(
        meeting=meeting,
        ner_status=MeetingAnalysisState.NerStatus.DONE,
        pipeline_version="web-live-ner-v1",
        completed_at=timezone.now(),
        metrics={"duration_sec": 12.5, "latency_sec": 10.0},
    )
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="CRM",
        normalized_text="CRM",
        category=EntityCategory.SYSTEM,
        pipeline_version="web-live-ner-v1",
        confidence=0.9,
    )
    NerRunJob.objects.create(
        meeting=meeting,
        status=NerRunJob.Status.SUCCEEDED,
        pipeline_version="web-live-ner-v1",
        started_at=timezone.now() - timedelta(seconds=13),
        completed_at=timezone.now(),
        metadata={"duration_sec": 12.5, "latency_sec": 10.0},
    )

    runs = list_ner_run_history(meeting)
    assert len(runs) == 1
    assert runs[0]["duration_sec"] == 12.5
    assert runs[0]["duration_label"] == "12.5s"

    record_ner_run_timing(meeting, duration_sec=12.5, latency_sec=10.0)
    supersede_active_non_gold_mentions(meeting, pipeline_version="web-live-ner-v2")
    EntityMention.objects.create(
        meeting=meeting,
        speaker_turn=turn,
        mention_text="Bitrix",
        normalized_text="Bitrix",
        category=EntityCategory.SYSTEM,
        pipeline_version="web-live-ner-v2",
        confidence=0.91,
    )
    state.refresh_from_db()
    state.pipeline_version = "web-live-ner-v2"
    state.metrics = {"duration_sec": 8.0}
    state.save(update_fields=["pipeline_version", "metrics", "updated_at"])

    runs = list_ner_run_history(meeting)
    assert len(runs) == 2
    active = next(run for run in runs if run["status"] == "active")
    rejected = next(run for run in runs if run["status"] == "rejected")
    assert active["duration_label"] == "8.0s"
    assert rejected["duration_label"] == "12.5s"
    assert not EntityMention.objects.filter(
        meeting=meeting,
        adjudication_status=EntityMention.AdjudicationStatus.REJECTED,
    ).exists()
    history = NerRunHistory.objects.get(meeting=meeting)
    assert history.mention_count == 1
    assert history.duration_sec == 12.5
    assert history.pipeline_version == "web-live-ner-v1"
    assert history.reason == "superseded_by_new_pipeline_version"


@pytest.mark.django_db
def test_asr_job_mark_succeeded_stores_duration_sec() -> None:
    project = Project.objects.create(name="ASR Duration")
    meeting = Meeting.objects.create(project=project, title="Timed ASR")
    job = AsrRunJob.objects.create(meeting=meeting)
    job.mark_running()
    job.mark_succeeded(metadata={"transcription_time_s": 3.2, "rtf": 0.1})
    job.refresh_from_db()
    assert job.metadata.get("transcription_time_s") == 3.2
    assert "duration_sec" in job.metadata
    assert job.metadata["duration_sec"] >= 0


@pytest.mark.django_db
def test_annotate_meeting_asr_actions_includes_rtf_in_timing_label() -> None:
    User = get_user_model()
    user = User.objects.create_user(email="asr-rtf@example.com", password="password")
    project = Project.objects.create(name="ASR RTF Chip")
    meeting = Meeting.objects.create(project=project, title="Chip")
    job = AsrRunJob.objects.create(meeting=meeting)
    job.mark_running()
    job.mark_succeeded(
        metadata={"transcription_time_s": 51.8, "rtf": 0.049, "duration_s": 1053.9}
    )

    annotate_meeting_asr_actions(user, meeting)

    assert meeting.asr_duration_sec == 51.8
    assert meeting.asr_duration_label == "51.8s"
    assert meeting.asr_rtf == 0.049
    assert meeting.asr_rtf_label == "RTF 0.049"
    assert meeting.asr_timing_label == "51.8s · RTF 0.049"
