import uuid
from django.db import models
from django.db.models import Q
from django.utils import timezone
from django.utils.translation import gettext_lazy as _


class Speaker(models.Model):
    """
    A person or voice source participating in meetings within a project.
    Can be a system user, an external participant, or even a system voice.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    # Optional link to a system user if they have an account
    user = models.ForeignKey(
        'core.User', on_delete=models.SET_NULL, null=True, blank=True
    )
    project = models.ForeignKey('projects.Project', on_delete=models.CASCADE)
    display_name = models.TextField()
    # Contextual role in meetings (e.g., 'Moderator', 'Expert'), 
    # distinct from formal ProjectMemberRole.
    role = models.TextField(blank=True)
    department = models.TextField(blank=True)
    # Used to filter human insights from system notifications or AI assistants
    speaker_type = models.TextField(default='human')  # 'human', 'system', 'unknown'
    is_internal = models.BooleanField(default=True)
    external_refs = models.JSONField(default=dict)

    class Meta:
        db_table = 'speakers'
        unique_together = ('project', 'display_name')

    def __str__(self):
        return self.display_name


class Meeting(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey('projects.Project', on_delete=models.CASCADE)
    organizer_membership = models.ForeignKey(
        'projects.ProjectMembership', on_delete=models.SET_NULL, null=True, blank=True
    )
    title = models.TextField()
    sample_id = models.CharField(max_length=128, blank=True, db_index=True)
    meeting_date = models.DateField(null=True, blank=True)
    source_file_path = models.TextField(blank=True)
    audio_file_path = models.TextField(blank=True)
    transcript_json_path = models.TextField(blank=True)
    telemost_txt_path = models.TextField(blank=True)
    asr_model = models.TextField(blank=True)
    duration_s = models.FloatField(null=True, blank=True)
    language = models.TextField(default='ru')
    pipeline_metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'meetings'

    def __str__(self):
        return self.title


class MeetingSpeaker(models.Model):
    """
    Represents a speaker's presence in a specific meeting.
    Maps technical diarization labels to project-level Speaker entities.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey(Meeting, on_delete=models.CASCADE)
    # The identified Speaker entity. Can be NULL until identification is performed.
    speaker = models.ForeignKey(Speaker, on_delete=models.SET_NULL, null=True, blank=True)
    project_membership = models.ForeignKey(
        'projects.ProjectMembership', on_delete=models.SET_NULL, null=True, blank=True
    )
    # Technical label from the diarization engine (e.g., 'Speaker_1', 'Speaker_2')
    local_label = models.TextField(blank=True)
    confidence = models.FloatField(null=True, blank=True)
    # True if the mapping between local_label and speaker is confirmed
    is_identified = models.BooleanField(default=False)
    cluster_metadata = models.JSONField(default=dict)

    class Meta:
        db_table = 'meeting_speakers'
        unique_together = ('meeting', 'local_label')


class AsrRunJob(models.Model):
    """
    Operational state for a web ASR executor job.

    Distinct from MeetingAnalysisState: this tracks queue/claim/completion of ASR;
    NER readiness is set only after successful transcript import.
    """

    class Status(models.TextChoices):
        QUEUED = 'queued', _('Queued')
        RUNNING = 'running', _('Running')
        SUCCEEDED = 'succeeded', _('Succeeded')
        FAILED = 'failed', _('Failed')

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey(
        Meeting,
        on_delete=models.CASCADE,
        related_name='asr_run_jobs',
    )
    requested_by = models.ForeignKey(
        'core.User',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='requested_asr_run_jobs',
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.QUEUED,
    )
    enable_diarization = models.BooleanField(default=True)
    error_code = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'asr_run_jobs'
        indexes = [
            models.Index(fields=['status', 'created_at'], name='asr_job_status_created_idx'),
            models.Index(fields=['meeting', 'status'], name='asr_job_meeting_status_idx'),
            models.Index(fields=['requested_by', 'created_at'], name='asr_job_requester_idx'),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['meeting'],
                condition=Q(status__in=['queued', 'running']),
                name='uniq_active_asr_job_per_meeting',
            ),
        ]

    def __str__(self) -> str:
        return f'AsrRunJob({self.status}) for {self.meeting_id}'

    @property
    def is_active(self) -> bool:
        return self.status in {self.Status.QUEUED, self.Status.RUNNING}

    def mark_running(self) -> None:
        """Claim the job for execution without touching MeetingAnalysisState."""
        self.status = self.Status.RUNNING
        self.started_at = timezone.now()
        self.error_code = ''
        self.error_message = ''
        self.save(
            update_fields=[
                'status',
                'started_at',
                'error_code',
                'error_message',
                'updated_at',
            ]
        )

    def mark_succeeded(self, metadata=None) -> None:
        """Mark the job succeeded; optionally merge executor diagnostics."""
        from apps.meetings.formatting import wall_clock_duration_sec

        self.status = self.Status.SUCCEEDED
        self.completed_at = timezone.now()
        update_fields = ['status', 'completed_at', 'updated_at']
        merged = {**(self.metadata or {})}
        if metadata:
            merged.update(metadata)
        duration_sec = wall_clock_duration_sec(self.started_at, self.completed_at)
        if duration_sec is not None:
            merged['duration_sec'] = duration_sec
        if merged != (self.metadata or {}):
            self.metadata = merged
            update_fields.append('metadata')
        self.save(update_fields=update_fields)

    def mark_failed(self, exc_or_code, message=None, metadata=None) -> None:
        """Mark the job failed with a sanitized UI message; keep raw text in metadata."""
        from apps.analysis.services import sanitize_ner_error_message
        from apps.meetings.formatting import wall_clock_duration_sec

        if isinstance(exc_or_code, BaseException):
            error_code = exc_or_code.__class__.__name__
            raw_message = message if message is not None else str(exc_or_code)
        else:
            error_code = str(exc_or_code or 'ASR_JOB_FAILED')
            raw_message = message or error_code

        self.status = self.Status.FAILED
        self.completed_at = timezone.now()
        self.error_code = error_code
        self.error_message = sanitize_ner_error_message(raw_message)

        merged = {**(self.metadata or {})}
        if metadata:
            merged.update(metadata)
        merged['raw_error_message'] = str(raw_message)[:2000]
        duration_sec = wall_clock_duration_sec(self.started_at, self.completed_at)
        if duration_sec is not None:
            merged['duration_sec'] = duration_sec
        self.metadata = merged

        self.save(
            update_fields=[
                'status',
                'completed_at',
                'error_code',
                'error_message',
                'metadata',
                'updated_at',
            ]
        )
