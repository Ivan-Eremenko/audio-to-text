"""Tests for ADR-014 speaker identity resolution on EntitySummary."""

from __future__ import annotations

import pytest
from django.contrib.auth import get_user_model

from apps.analysis.entity_summary_identity import resolve_meeting_speaker_identity
from apps.meetings.models import Meeting, MeetingSpeaker, Speaker
from apps.projects.models import Project, ProjectMembership

User = get_user_model()


@pytest.mark.django_db
def test_none_speaker_is_insufficient() -> None:
    identity = resolve_meeting_speaker_identity(None)
    assert identity.identity_basis == "insufficient"
    assert identity.meeting_speaker_id is None
    assert identity.is_identified is False


@pytest.mark.django_db
def test_membership_outranks_identified_speaker() -> None:
    project = Project.objects.create(name="I")
    user = User.objects.create_user(email="alice@example.test", password="password")
    membership = ProjectMembership.objects.create(
        project=project, user=user, display_name="Alice"
    )
    speaker = Speaker.objects.create(project=project, display_name="Alice")
    meeting = Meeting.objects.create(project=project, title="M", sample_id="id1")
    ms = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_1",
        project_membership=membership,
        speaker=speaker,
        is_identified=True,
    )
    identity = resolve_meeting_speaker_identity(ms)
    assert identity.identity_basis == "project_membership"
    assert identity.project_membership_id == membership.id
    assert identity.speaker_id == speaker.id
    assert identity.is_identified is True
    assert identity.speaker_label == "Alice"


@pytest.mark.django_db
def test_identified_speaker_without_membership() -> None:
    project = Project.objects.create(name="I2")
    speaker = Speaker.objects.create(project=project, display_name="Bob")
    meeting = Meeting.objects.create(project=project, title="M", sample_id="id2")
    ms = MeetingSpeaker.objects.create(
        meeting=meeting,
        local_label="Speaker_2",
        speaker=speaker,
        is_identified=True,
    )
    identity = resolve_meeting_speaker_identity(ms)
    assert identity.identity_basis == "identified_speaker"
    assert identity.project_membership_id is None
    assert identity.speaker_id == speaker.id
    assert identity.is_identified is True


@pytest.mark.django_db
def test_local_label_is_meeting_local_and_not_an_identity_key() -> None:
    project = Project.objects.create(name="I3")
    meeting = Meeting.objects.create(project=project, title="M", sample_id="id3")
    ms = MeetingSpeaker.objects.create(meeting=meeting, local_label="Speaker_1")
    identity = resolve_meeting_speaker_identity(ms)
    assert identity.identity_basis == "meeting_local"
    assert identity.speaker_id is None
    assert identity.is_identified is False
    assert identity.speaker_label == "Speaker_1"
