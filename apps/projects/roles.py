PROJECT_ROLE_DEFAULTS = {
    "project_manager": (
        "Project Manager",
        "Can view and edit all meetings, manage participants, and run review workflows.",
    ),
    "analyst": (
        "Analyst",
        "Can view project meetings and edit assigned or participated meetings.",
    ),
    "viewer_full": (
        "Viewer Full",
        "Can view all meetings in the project without editing rights.",
    ),
    "viewer": (
        "Viewer",
        "Can view only meetings where they participate.",
    ),
}


def ensure_project_roles(project):
    from apps.projects.models import ProjectMemberRole

    for code, (name, description) in PROJECT_ROLE_DEFAULTS.items():
        ProjectMemberRole.objects.get_or_create(
            project=project,
            code=code,
            defaults={"name": name, "description": description},
        )
