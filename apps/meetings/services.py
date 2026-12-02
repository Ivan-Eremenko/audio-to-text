"""Meeting domain helpers (delete, rename, media cleanup)."""

from __future__ import annotations

import shutil
from pathlib import Path

from django.conf import settings
from django.utils.translation import gettext as _

from apps.analysis.services import delete_orphan_dictionary_entities
from apps.meetings.models import Meeting


class MeetingRenameError(ValueError):
    """Raised when a meeting cannot be renamed (e.g. empty title)."""


def rename_meeting(meeting: Meeting, title: str) -> Meeting:
    """Update meeting display title only; does not change sample_id."""
    resolved = (title or "").strip()
    if not resolved:
        raise MeetingRenameError(_("Meeting title is required."))
    meeting.title = resolved
    meeting.save(update_fields=["title"])
    return meeting


def delete_meeting(meeting: Meeting) -> None:
    """
    Hard-delete a meeting: DB CASCADE, media directory, project orphan entities.

    Does not remove project-level Speaker rows.
    """
    project = meeting.project
    meeting_id = meeting.id
    meeting.delete()

    meeting_dir = Path(settings.MEDIA_ROOT) / "meetings" / str(meeting_id)
    if meeting_dir.exists():
        shutil.rmtree(meeting_dir, ignore_errors=True)

    delete_orphan_dictionary_entities(project=project)
