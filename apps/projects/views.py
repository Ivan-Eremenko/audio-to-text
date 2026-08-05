from django.contrib.auth.decorators import login_required
from django.core.exceptions import PermissionDenied
from django.db.models import Count, Q
from django.shortcuts import get_object_or_404, render
from django.urls import reverse
from django.utils.formats import date_format

from apps.meetings.models import Meeting
from apps.meetings.utils import sync_speaker_membership_links
from apps.projects.models import Project, ProjectMembership
from apps.projects.permissions import get_accessible_meetings


def _require_project_team_access(user, project):
    accessible_meetings = get_accessible_meetings(user).filter(project=project)
    if (
        not accessible_meetings.exists()
        and not user.is_staff
        and not user.is_superuser
    ):
        raise PermissionDenied
    return accessible_meetings


def _meeting_date_label(meeting):
    value = meeting.meeting_date or meeting.created_at
    return date_format(value, "M j, Y")


def _membership_participated_meetings(membership, accessible_meetings):
    return (
        accessible_meetings.filter(
            Q(meetingspeaker__project_membership=membership)
            | Q(organizer_membership=membership)
        )
        .distinct()
        .order_by("-meeting_date", "-created_at", "title")
    )


@login_required
def project_team(request, project_id):
    project = get_object_or_404(Project, id=project_id)
    accessible_meetings = _require_project_team_access(request.user, project)

    # Heal links created via speaker+user without an explicit project member select.
    sync_speaker_membership_links(project)

    memberships = (
        ProjectMembership.objects.filter(project=project)
        .select_related("user", "role", "speaker")
        .annotate(
            meeting_count=Count(
                "meetingspeaker",
                filter=Q(meetingspeaker__meeting__in=accessible_meetings),
                distinct=True,
            )
            + Count(
                "meeting",
                filter=Q(meeting__in=accessible_meetings),
                distinct=True,
            )
        )
        .order_by("-is_project_manager", "role__code", "display_name", "user__email")
    )

    from_meeting = None
    from_meeting_id = request.GET.get("from_meeting")
    if from_meeting_id:
        from_meeting = accessible_meetings.filter(id=from_meeting_id).first()

    return render(
        request,
        "projects/team.html",
        {
            "project": project,
            "memberships": memberships,
            "meetings_count": accessible_meetings.count(),
            "from_meeting": from_meeting,
        },
    )


@login_required
def member_meetings(request, project_id, membership_id):
    """Popup partial: accessible meetings that count toward team participation."""
    project = get_object_or_404(Project, id=project_id)
    accessible_meetings = _require_project_team_access(request.user, project)
    membership = get_object_or_404(
        ProjectMembership.objects.select_related("user"),
        id=membership_id,
        project=project,
    )

    meetings = list(_membership_participated_meetings(membership, accessible_meetings))
    speaker_meeting_ids = set(
        Meeting.objects.filter(
            id__in=[m.id for m in meetings],
            meetingspeaker__project_membership=membership,
        ).values_list("id", flat=True)
    )
    meeting_rows = []
    for meeting in meetings:
        roles = []
        if meeting.id in speaker_meeting_ids:
            roles.append("Speaker")
        if meeting.organizer_membership_id == membership.id:
            roles.append("Organizer")
        meeting_rows.append(
            {
                "title": meeting.title,
                "date_label": _meeting_date_label(meeting),
                "role_label": " · ".join(roles) or "—",
                "href": reverse("meetings:detail", args=[meeting.id]),
            }
        )

    member_name = membership.display_name or membership.user.email
    return render(
        request,
        "projects/partials/member_meetings_panel.html",
        {
            "project": project,
            "member_name": member_name,
            "meetings": meeting_rows,
            "empty_message": "No meetings found for this member.",
        },
    )
