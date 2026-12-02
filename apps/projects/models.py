import uuid
from django.db import models
from django.utils.translation import gettext_lazy as _


class ProjectStatus(models.TextChoices):
    """
    Possible states of a Project.
    """
    DRAFT = 'draft', _('Draft')
    ACTIVE = 'active', _('Active')
    PAUSED = 'paused', _('Paused')
    STOPPED = 'stopped', _('Stopped')
    FINISHED = 'finished', _('Finished')
    ARCHIVED = 'archived', _('Archived')


class Project(models.Model):
    """
    A high-level container for meetings and analysis.
    Projects help organize work by client, product, or specific initiative.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    name = models.TextField()
    description = models.TextField(blank=True)
    status = models.CharField(
        max_length=20,
        choices=ProjectStatus.choices,
        default=ProjectStatus.ACTIVE
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'projects'

    def __str__(self):
        return self.name

    def save(self, *args, **kwargs):
        is_new = self._state.adding
        super().save(*args, **kwargs)
        if is_new:
            from apps.projects.roles import ensure_project_roles

            ensure_project_roles(self)


class ProjectMemberRole(models.Model):
    """
    Custom roles defined within a specific project (e.g., 'Lead Analyst', 'Stakeholder').
    Allows for flexible permission management per project.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(Project, on_delete=models.CASCADE)
    # Unique identifier for the role within the project (e.g., 'analyst')
    code = models.TextField()
    # Human-readable name of the role (e.g., 'Senior Analyst')
    name = models.TextField()
    description = models.TextField(blank=True)

    class Meta:
        db_table = 'project_member_roles'
        unique_together = ('project', 'code')

    def __str__(self):
        return f'{self.project}:{self.code}'


class ProjectMembership(models.Model):
    """
    Links a User to a Project with a specific role.
    Tracks project-specific attributes like display name and manager status.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(Project, on_delete=models.CASCADE)
    user = models.ForeignKey('core.User', on_delete=models.CASCADE)
    speaker = models.ForeignKey(
        'meetings.Speaker', on_delete=models.SET_NULL, null=True, blank=True
    )
    role = models.ForeignKey(
        ProjectMemberRole, on_delete=models.SET_NULL, null=True, blank=True
    )
    # Flag to indicate if the user has administrative rights over the project
    is_project_manager = models.BooleanField(default=False)
    # Flag to distinguish between internal team members and external stakeholders/clients
    is_internal = models.BooleanField(default=True)
    # Custom name to display for this user within the project context
    display_name = models.TextField(blank=True)
    joined_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'project_memberships'
        unique_together = ('project', 'user')

    def __str__(self):
        return f'{self.project}:{self.user}'
