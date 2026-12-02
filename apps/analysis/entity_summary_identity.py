"""Speaker identity resolution for EntitySummary positions (ADR-014)."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from django.utils.translation import gettext as _


@dataclass(frozen=True)
class SummarySpeakerIdentity:
    meeting_speaker_id: UUID | None
    project_membership_id: UUID | None
    speaker_id: UUID | None
    identity_basis: str
    is_identified: bool
    speaker_label: str


def speaker_display_label(meeting_speaker) -> str:
    if meeting_speaker is None:
        return _("Unknown speaker")
    if meeting_speaker.speaker_id and meeting_speaker.speaker:
        label = meeting_speaker.speaker.display_name
    else:
        label = meeting_speaker.local_label
    return (label or "").strip() or _("Unknown speaker")


def resolve_meeting_speaker_identity(meeting_speaker) -> SummarySpeakerIdentity:
    """
    Resolve identity with ADR-014 priority: membership → identified speaker
    → meeting-local → insufficient. ``local_label`` is display-only.
    """
    if meeting_speaker is None:
        return SummarySpeakerIdentity(
            meeting_speaker_id=None,
            project_membership_id=None,
            speaker_id=None,
            identity_basis="insufficient",
            is_identified=False,
            speaker_label=_("Unknown speaker"),
        )

    label = speaker_display_label(meeting_speaker)
    membership_id = meeting_speaker.project_membership_id
    identified = bool(meeting_speaker.is_identified and meeting_speaker.speaker_id)
    speaker_id = meeting_speaker.speaker_id if identified else None

    if membership_id:
        return SummarySpeakerIdentity(
            meeting_speaker_id=meeting_speaker.id,
            project_membership_id=membership_id,
            speaker_id=speaker_id,
            identity_basis="project_membership",
            is_identified=identified,
            speaker_label=label,
        )
    if identified:
        return SummarySpeakerIdentity(
            meeting_speaker_id=meeting_speaker.id,
            project_membership_id=None,
            speaker_id=speaker_id,
            identity_basis="identified_speaker",
            is_identified=True,
            speaker_label=label,
        )
    return SummarySpeakerIdentity(
        meeting_speaker_id=meeting_speaker.id,
        project_membership_id=None,
        speaker_id=None,
        identity_basis="meeting_local",
        is_identified=False,
        speaker_label=label,
    )
