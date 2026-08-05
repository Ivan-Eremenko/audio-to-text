from django.db.models import Q

from apps.meetings.models import Meeting
from apps.projects.models import ProjectMembership


PROJECT_MANAGER = "project_manager"
ANALYST = "analyst"
VIEWER_FULL = "viewer_full"
VIEWER = "viewer"

VIEW_ROLES = {PROJECT_MANAGER, ANALYST, VIEWER_FULL, VIEWER}
EDIT_ROLES = {PROJECT_MANAGER, ANALYST}


def _is_global_admin(user):
    return bool(
        user
        and user.is_authenticated
        and (getattr(user, "is_staff", False) or getattr(user, "is_superuser", False))
    )


def _membership_for_project(user, project):
    if not user or not user.is_authenticated or not project:
        return None
    return (
        ProjectMembership.objects.select_related("role")
        .filter(project=project, user=user)
        .first()
    )


def _membership_role_code(membership):
    return membership.role.code if membership and membership.role else ""


def _is_project_manager(membership):
    return bool(
        membership
        and (
            membership.is_project_manager
            or _membership_role_code(membership) == PROJECT_MANAGER
        )
    )


def _is_meeting_participant(membership, meeting):
    if not membership or not meeting:
        return False
    if meeting.organizer_membership_id == membership.id:
        return True
    return Meeting.objects.filter(
        id=meeting.id,
        meetingspeaker__project_membership=membership,
    ).exists()


def get_accessible_meetings(user):
    if _is_global_admin(user):
        return Meeting.objects.all()
    if not user or not user.is_authenticated:
        return Meeting.objects.none()
    memberships = ProjectMembership.objects.filter(user=user).select_related("role")
    unrestricted_project_ids = []
    participant_membership_ids = []
    for membership in memberships:
        role_code = _membership_role_code(membership)
        if _is_project_manager(membership) or role_code in {ANALYST, VIEWER_FULL} or not role_code:
            unrestricted_project_ids.append(membership.project_id)
        elif role_code == VIEWER:
            participant_membership_ids.append(membership.id)

    query = Q(pk__isnull=True)
    if unrestricted_project_ids:
        query |= Q(project_id__in=unrestricted_project_ids)
    if participant_membership_ids:
        query |= Q(organizer_membership_id__in=participant_membership_ids)
        query |= Q(meetingspeaker__project_membership_id__in=participant_membership_ids)
    return Meeting.objects.filter(query).distinct()


def can_view_meeting(user, meeting):
    if _is_global_admin(user):
        return True
    membership = _membership_for_project(user, getattr(meeting, "project", None))
    if not membership:
        return False
    role_code = _membership_role_code(membership)
    if _is_project_manager(membership) or not role_code or role_code in {ANALYST, VIEWER_FULL}:
        return True
    if role_code == VIEWER:
        return _is_meeting_participant(membership, meeting)
    return role_code in VIEW_ROLES


def can_edit_meeting(user, meeting):
    if _is_global_admin(user):
        return True
    membership = _membership_for_project(user, getattr(meeting, "project", None))
    if not membership:
        return False
    if _is_project_manager(membership):
        return True
    role_code = _membership_role_code(membership)
    if role_code == ANALYST:
        return _is_meeting_participant(membership, meeting)
    return role_code in EDIT_ROLES


def can_review_meeting(user, meeting):
    return can_edit_meeting(user, meeting)


def can_overwrite_ner_for_meeting(user, meeting):
    """Only project managers (and staff) may supersede NER or use JSONL import."""
    if _is_global_admin(user):
        return True
    membership = _membership_for_project(user, getattr(meeting, "project", None))
    return _is_project_manager(membership)


def can_run_ner_action(user, meeting):
    """
    Gate Run/Retry/Rerun (live or JSONL).

    First run and retry (pending/error) use can_edit_meeting.
    Rerun/overwrite (review/done) additionally requires project manager.
    """
    if not can_edit_meeting(user, meeting):
        return False
    from apps.analysis.models import MeetingAnalysisState

    state = getattr(meeting, "analysis_state", None)
    status = (
        state.ner_status
        if state is not None
        else MeetingAnalysisState.NerStatus.PENDING
    ) or MeetingAnalysisState.NerStatus.PENDING
    if status in {
        MeetingAnalysisState.NerStatus.REVIEW,
        MeetingAnalysisState.NerStatus.DONE,
    }:
        return can_overwrite_ner_for_meeting(user, meeting)
    return True


def can_import_meeting_to_project(user, project):
    """
    Project-level check for creating/updating meetings via transcript import.

    Unlike can_edit_meeting(), this does not require an existing Meeting.
    Staff/superusers, project managers, and analysts may import.
    """
    if _is_global_admin(user):
        return True
    membership = _membership_for_project(user, project)
    if not membership:
        return False
    if _is_project_manager(membership):
        return True
    return _membership_role_code(membership) == ANALYST


def get_importable_projects(user):
    """Projects the user may import transcript JSON into."""
    from apps.projects.models import Project

    if _is_global_admin(user):
        return Project.objects.all().order_by("name")
    if not user or not user.is_authenticated:
        return Project.objects.none()
    return (
        Project.objects.filter(
            Q(projectmembership__user=user, projectmembership__is_project_manager=True)
            | Q(
                projectmembership__user=user,
                projectmembership__role__code=ANALYST,
            )
        )
        .distinct()
        .order_by("name")
    )


def accessible_project_filter(user, prefix="project"):
    if _is_global_admin(user):
        return Q()
    if not user or not user.is_authenticated:
        return Q(pk__isnull=True)
    return Q(**{f"{prefix}__projectmembership__user": user})


def managed_project_ids(user):
    """Project IDs where the user is a project manager (empty for staff — use all)."""
    if not user or not user.is_authenticated:
        return []
    return list(
        ProjectMembership.objects.filter(user=user)
        .filter(Q(is_project_manager=True) | Q(role__code=PROJECT_MANAGER))
        .values_list("project_id", flat=True)
    )


def can_cleanup_orphan_entities(user):
    """Staff/superuser, or any project manager, may purge orphan dictionary rows."""
    if _is_global_admin(user):
        return True
    return bool(managed_project_ids(user))
