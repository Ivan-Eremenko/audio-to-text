from django.db import migrations


ROLE_DEFAULTS = {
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


def seed_project_roles(apps, schema_editor):
    Project = apps.get_model("projects", "Project")
    ProjectMemberRole = apps.get_model("projects", "ProjectMemberRole")
    for project in Project.objects.all():
        for code, (name, description) in ROLE_DEFAULTS.items():
            ProjectMemberRole.objects.get_or_create(
                project=project,
                code=code,
                defaults={"name": name, "description": description},
            )


class Migration(migrations.Migration):
    dependencies = [
        ("projects", "0002_projectmembership_speaker"),
    ]

    operations = [
        migrations.RunPython(seed_project_roles, migrations.RunPython.noop),
    ]
