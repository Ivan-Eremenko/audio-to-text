import re

from apps.meetings.models import MeetingSpeaker, Speaker
from apps.projects.models import ProjectMembership


def normalize_sample_id(value: str | None, *, default: str = "meeting") -> str:
    """
    Convert transcript titles/ids into the canonical id used by turn ids and datasets.
    """
    raw_value = (value or "").strip().lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", raw_value).strip("_")
    return normalized or default


def sync_speaker_membership_links(project) -> None:
    """
    Heal missing membership↔speaker FKs when Speaker.user already points at a member.

    Speakers-page "Save identity" can link MeetingSpeaker.speaker + Speaker.user
    without selecting Project member. Team page and viewer access both rely on
    ProjectMembership.speaker and MeetingSpeaker.project_membership.
    """
    speakers_by_user = {}
    for speaker in Speaker.objects.filter(
        project=project,
        user_id__isnull=False,
    ).order_by("display_name"):
        speakers_by_user.setdefault(speaker.user_id, speaker)

    memberships = list(ProjectMembership.objects.filter(project=project))
    for membership in memberships:
        if membership.speaker_id:
            continue
        speaker = speakers_by_user.get(membership.user_id)
        if speaker:
            membership.speaker = speaker
            membership.save(update_fields=["speaker"])

    membership_by_user = {m.user_id: m for m in memberships}
    pending = []
    for meeting_speaker in MeetingSpeaker.objects.filter(
        meeting__project=project,
        speaker__isnull=False,
        project_membership__isnull=True,
        speaker__user_id__isnull=False,
    ).select_related("speaker"):
        membership = membership_by_user.get(meeting_speaker.speaker.user_id)
        if membership:
            meeting_speaker.project_membership = membership
            pending.append(meeting_speaker)
    if pending:
        MeetingSpeaker.objects.bulk_update(pending, ["project_membership"])
