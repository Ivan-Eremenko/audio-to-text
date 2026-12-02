"""Project write-side helpers for web MVP entry points."""

from __future__ import annotations

from django.db import transaction
from django.utils.translation import gettext as _

from apps.projects.models import Project, ProjectMemberRole, ProjectMembership, ProjectStatus
from apps.projects.roles import ensure_project_roles


class ProjectCreateError(Exception):
    """Domain error while creating a project."""


@transaction.atomic
def create_project_for_user(
    user,
    *,
    name: str,
    description: str = "",
) -> Project:
    """
    Create a project and make ``user`` its project manager.

    Role rows are seeded via ``Project.save`` → ``ensure_project_roles``.
    """
    cleaned_name = (name or "").strip()
    if not cleaned_name:
        raise ProjectCreateError(_("Project name is required."))
    if user is None or not getattr(user, "is_authenticated", False):
        raise ProjectCreateError(_("Authentication required to create a project."))

    project = Project.objects.create(
        name=cleaned_name,
        description=(description or "").strip(),
        status=ProjectStatus.ACTIVE,
    )
    ensure_project_roles(project)
    role = ProjectMemberRole.objects.get(project=project, code="project_manager")
    ProjectMembership.objects.create(
        project=project,
        user=user,
        role=role,
        is_project_manager=True,
        is_internal=True,
        display_name=getattr(user, "email", "") or "",
    )
    return project
