import uuid

from django.db import models
from django.db.models import Q
from django.utils import timezone
from django.utils.translation import gettext_lazy as _

from apps.analysis.fields import SqliteSafeVectorField
from src.embeddings.cohort import EMBEDDING_VECTOR_DIMENSIONS


class EntityCategory(models.TextChoices):
    """
    Taxonomy for Named Entity Recognition (NER).
    Defines the types of entities that can be extracted from meeting transcripts.
    """
    BUSINESS_PROCESS = 'business_process', _('Business Process')
    SYSTEM = 'system', _('System')
    DOCUMENT = 'document', _('Document')
    REQUIREMENT = 'requirement', _('Requirement')
    CONSTRAINT = 'constraint', _('Constraint')
    METRIC = 'metric', _('Metric')
    ROLE = 'role', _('Role')
    DECISION = 'decision', _('Decision')
    PRODUCT_GROUP = 'product_group', _('Product Group')


class EntityDictionary(models.Model):
    """
    A canonical dictionary of entities (Single Source of Truth).
    Used to group different mentions of the same object under one 'canonical_name'.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        'projects.Project', on_delete=models.CASCADE, null=True, blank=True
    )
    # The 'gold standard' name for the entity (e.g., 'Bitrix24' for mentions like 'our CRM')
    canonical_name = models.TextField()
    category = models.CharField(max_length=50, choices=EntityCategory.choices)
    description = models.TextField(blank=True)
    # List of name variants found in transcripts that map to this canonical entity
    aliases = models.JSONField(default=list)
    confidence = models.FloatField(null=True, blank=True)
    # Provenance: how this entity was created/verified ('llm_canonicalized' or 'manual')
    canonicalization_method = models.TextField(blank=True)  # 'llm_canonicalized', 'manual'
    source = models.TextField(blank=True)  # 'gold_v2', 'llm_draft'
    taxonomy_version = models.TextField(default='v0.1')

    class Meta:
        db_table = 'entity_dictionary'
        constraints = [
            models.UniqueConstraint(
                fields=['project', 'canonical_name', 'category'],
                name='uniq_entity_dictionary_project_name_category',
            ),
            models.UniqueConstraint(
                fields=['canonical_name', 'category'],
                condition=models.Q(project__isnull=True),
                name='uniq_global_entity_dictionary_name_category',
            ),
        ]

    def __str__(self):
        return f'{self.canonical_name} ({self.category})'


class MeetingAnalysisState(models.Model):
    """
    Per-meeting NER/analysis lifecycle state for list screens and review workflow.
    Entity counts remain derived from EntityMention queries.
    """
    class NerStatus(models.TextChoices):
        PENDING = 'pending', _('Pending')
        RUNNING = 'running', _('Running')
        DONE = 'done', _('Done')
        REVIEW = 'review', _('Review')
        ERROR = 'error', _('Error')

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.OneToOneField(
        'meetings.Meeting',
        on_delete=models.CASCADE,
        related_name='analysis_state',
    )
    ner_status = models.CharField(
        max_length=20,
        choices=NerStatus.choices,
        default=NerStatus.PENDING,
    )
    # Provenance: version of the extraction pipeline used
    pipeline_version = models.TextField(blank=True)
    # Provenance: ID of the specific ML model used
    model_id = models.TextField(blank=True)
    # Confidence threshold for flagging mentions for human review
    review_threshold = models.FloatField(default=0.70)
    # Timestamp when the analysis run started
    started_at = models.DateTimeField(null=True, blank=True)
    # Timestamp when the analysis run finished
    completed_at = models.DateTimeField(null=True, blank=True)
    # Last time any part of the meeting was processed
    last_processed_at = models.DateTimeField(null=True, blank=True)
    # Machine-readable error code if ner_status is 'error'
    error_code = models.TextField(blank=True)
    # Human-readable error message
    error_message = models.TextField(blank=True)
    # Technical metrics from the run (e.g. processing time, token counts)
    metrics = models.JSONField(default=dict)
    # Extensible storage for pipeline-specific state or flags
    metadata = models.JSONField(default=dict)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'meeting_analysis_states'
        indexes = [
            models.Index(fields=['ner_status'], name='analysis_state_ner_idx'),
        ]


class NerRunJob(models.Model):
    """
    Operational state for a live web NER executor job.

    Distinct from MeetingAnalysisState: this tracks queue/claim/completion of an
    executor task; MeetingAnalysisState remains the data-readiness lifecycle.
    """

    class Status(models.TextChoices):
        QUEUED = 'queued', _('Queued')
        RUNNING = 'running', _('Running')
        SUCCEEDED = 'succeeded', _('Succeeded')
        FAILED = 'failed', _('Failed')

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey(
        'meetings.Meeting',
        on_delete=models.CASCADE,
        related_name='ner_run_jobs',
    )
    requested_by = models.ForeignKey(
        'core.User',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='requested_ner_run_jobs',
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.QUEUED,
    )
    experiment_id = models.TextField(default='E5')
    pipeline_version = models.TextField(default='web-live-ner-v1')
    review_threshold = models.FloatField(default=0.70)
    context_window = models.PositiveSmallIntegerField(default=1)
    context_mode = models.CharField(
        max_length=16,
        choices=[
            ('window', _('Window')),
            ('history', _('History')),
        ],
        default='history',
    )
    history_full_threshold = models.PositiveSmallIntegerField(default=10)
    history_recent_full = models.PositiveSmallIntegerField(default=5)
    limit_turns = models.PositiveIntegerField(null=True, blank=True)
    error_code = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    mentions_created = models.PositiveIntegerField(default=0)
    turns_matched = models.PositiveIntegerField(default=0)
    rows_read = models.PositiveIntegerField(default=0)
    rows_with_turn_id = models.PositiveIntegerField(default=0)
    chunks_total = models.PositiveIntegerField(default=0)
    chunks_processed = models.PositiveIntegerField(default=0)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'ner_run_jobs'
        indexes = [
            models.Index(fields=['status', 'created_at'], name='ner_job_status_created_idx'),
            models.Index(fields=['meeting', 'status'], name='ner_job_meeting_status_idx'),
            models.Index(fields=['requested_by', 'created_at'], name='ner_job_requester_idx'),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['meeting'],
                condition=Q(status__in=['queued', 'running']),
                name='uniq_active_ner_job_per_meeting',
            ),
            models.CheckConstraint(
                condition=Q(review_threshold__gte=0.0) & Q(review_threshold__lte=1.0),
                name='ner_job_review_threshold_range',
            ),
            models.CheckConstraint(
                condition=Q(context_window__gte=0),
                name='ner_job_context_window_nonnegative',
            ),
            models.CheckConstraint(
                condition=Q(context_mode__in=['window', 'history']),
                name='ner_job_context_mode_valid',
            ),
            models.CheckConstraint(
                condition=Q(history_full_threshold__gte=1),
                name='ner_job_history_full_threshold_positive',
            ),
            models.CheckConstraint(
                condition=Q(history_recent_full__gte=1),
                name='ner_job_history_recent_full_positive',
            ),
            models.CheckConstraint(
                condition=Q(history_recent_full__lt=models.F('history_full_threshold')),
                name='ner_job_history_recent_lt_full',
            ),
            models.CheckConstraint(
                condition=Q(limit_turns__isnull=True) | Q(limit_turns__gte=1),
                name='ner_job_limit_turns_positive',
            ),
        ]

    def __str__(self) -> str:
        return f'NerRunJob({self.status}) for {self.meeting_id}'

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

    def mark_succeeded(self, result=None, metadata=None) -> None:
        """Mark the job succeeded and optionally copy counters from NerRunResult."""
        from apps.meetings.formatting import wall_clock_duration_sec

        self.status = self.Status.SUCCEEDED
        self.completed_at = timezone.now()
        update_fields = ['status', 'completed_at', 'updated_at']

        if result is not None:
            for field in (
                'mentions_created',
                'turns_matched',
                'rows_read',
                'rows_with_turn_id',
            ):
                if hasattr(result, field):
                    setattr(self, field, int(getattr(result, field) or 0))
                    update_fields.append(field)

        merged = {**(self.metadata or {})}
        if metadata:
            merged.update(metadata)
            for field in ('chunks_total', 'chunks_processed'):
                if field in metadata and metadata[field] is not None:
                    setattr(self, field, int(metadata[field] or 0))
                    update_fields.append(field)
        duration_sec = wall_clock_duration_sec(self.started_at, self.completed_at)
        if duration_sec is not None:
            merged['duration_sec'] = duration_sec
        if merged != (self.metadata or {}):
            self.metadata = merged
            update_fields.append('metadata')

        self.save(update_fields=update_fields)

    def mark_failed(self, exc_or_code, message=None, metadata=None) -> None:
        """Mark the job failed with a sanitized UI message; keep raw text in metadata."""
        # Lazy import avoids circular dependency with apps.analysis.services.
        from apps.analysis.services import sanitize_ner_error_message
        from apps.meetings.formatting import wall_clock_duration_sec

        if isinstance(exc_or_code, BaseException):
            error_code = exc_or_code.__class__.__name__
            raw_message = message if message is not None else str(exc_or_code)
        else:
            error_code = str(exc_or_code or 'NER_JOB_FAILED')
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


class EntitySummaryRunJob(models.Model):
    """
    Operational state for a web/CLI EntitySummary LLM job.

    Distinct from MeetingAnalysisState: this tracks queue/claim/completion;
    MeetingAnalysisState remains data-readiness / audit metadata.
    """

    class Status(models.TextChoices):
        QUEUED = 'queued', _('Queued')
        RUNNING = 'running', _('Running')
        SUCCEEDED = 'succeeded', _('Succeeded')
        FAILED = 'failed', _('Failed')

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey(
        'meetings.Meeting',
        on_delete=models.CASCADE,
        related_name='entity_summary_run_jobs',
    )
    requested_by = models.ForeignKey(
        'core.User',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='requested_entity_summary_run_jobs',
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.QUEUED,
    )
    triples_total = models.PositiveIntegerField(default=0)
    chunks_total = models.PositiveIntegerField(default=0)
    chunks_processed = models.PositiveIntegerField(default=0)
    summaries_created = models.PositiveIntegerField(default=0)
    error_code = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'entity_summary_run_jobs'
        indexes = [
            models.Index(fields=['status', 'created_at'], name='esum_job_status_created_idx'),
            models.Index(fields=['meeting', 'status'], name='esum_job_meeting_status_idx'),
            models.Index(fields=['requested_by', 'created_at'], name='esum_job_requester_idx'),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['meeting'],
                condition=Q(status__in=['queued', 'running']),
                name='uniq_active_entity_summary_job_per_meeting',
            ),
        ]

    def __str__(self) -> str:
        return f'EntitySummaryRunJob({self.status}) for {self.meeting_id}'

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

    def mark_succeeded(self, *, summaries_created=0, metadata=None) -> None:
        """Mark the job succeeded and copy final counters."""
        from apps.meetings.formatting import wall_clock_duration_sec

        self.status = self.Status.SUCCEEDED
        self.completed_at = timezone.now()
        self.summaries_created = int(summaries_created or 0)
        update_fields = [
            'status',
            'completed_at',
            'summaries_created',
            'updated_at',
        ]

        merged = {**(self.metadata or {})}
        if metadata:
            merged.update(metadata)
            for field in ('triples_total', 'chunks_total', 'chunks_processed'):
                if field in metadata and metadata[field] is not None:
                    setattr(self, field, int(metadata[field] or 0))
                    update_fields.append(field)
        duration_sec = wall_clock_duration_sec(self.started_at, self.completed_at)
        if duration_sec is not None:
            merged['duration_sec'] = duration_sec
            from apps.meetings.formatting import format_duration_label
            merged['duration_label'] = format_duration_label(duration_sec)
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
            error_code = str(exc_or_code or 'ENTITY_SUMMARY_JOB_FAILED')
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
            from apps.meetings.formatting import format_duration_label
            merged['duration_label'] = format_duration_label(duration_sec)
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


class MeetingSummaryRunJob(models.Model):
    """
    Operational state for a meeting-scoped MeetingSummary (context) LLM job.

    Distinct from MeetingAnalysisState and EntitySummaryRunJob. Does not write
    EntitySummary rows.
    """

    class Status(models.TextChoices):
        QUEUED = 'queued', _('Queued')
        RUNNING = 'running', _('Running')
        SUCCEEDED = 'succeeded', _('Succeeded')
        FAILED = 'failed', _('Failed')

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey(
        'meetings.Meeting',
        on_delete=models.CASCADE,
        related_name='meeting_summary_run_jobs',
    )
    requested_by = models.ForeignKey(
        'core.User',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='requested_meeting_summary_run_jobs',
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.QUEUED,
    )
    chunks_total = models.PositiveIntegerField(default=0)
    chunks_processed = models.PositiveIntegerField(default=0)
    error_code = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'meeting_summary_run_jobs'
        indexes = [
            models.Index(fields=['status', 'created_at'], name='msum_job_status_created_idx'),
            models.Index(fields=['meeting', 'status'], name='msum_job_meeting_status_idx'),
            models.Index(fields=['requested_by', 'created_at'], name='msum_job_requester_idx'),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['meeting'],
                condition=Q(status__in=['queued', 'running']),
                name='uniq_active_meeting_summary_job_per_meeting',
            ),
        ]

    def __str__(self) -> str:
        return f'MeetingSummaryRunJob({self.status}) for {self.meeting_id}'

    @property
    def is_active(self) -> bool:
        return self.status in {self.Status.QUEUED, self.Status.RUNNING}

    def mark_running(self) -> None:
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

    def mark_succeeded(self, *, metadata=None) -> None:
        from apps.meetings.formatting import wall_clock_duration_sec

        self.status = self.Status.SUCCEEDED
        self.completed_at = timezone.now()
        update_fields = [
            'status',
            'completed_at',
            'updated_at',
        ]

        merged = {**(self.metadata or {})}
        if metadata:
            merged.update(metadata)
            for field in ('chunks_total', 'chunks_processed'):
                if field in metadata and metadata[field] is not None:
                    setattr(self, field, int(metadata[field] or 0))
                    update_fields.append(field)
        duration_sec = wall_clock_duration_sec(self.started_at, self.completed_at)
        if duration_sec is not None:
            merged['duration_sec'] = duration_sec
            from apps.meetings.formatting import format_duration_label
            merged['duration_label'] = format_duration_label(duration_sec)
        if merged != (self.metadata or {}):
            self.metadata = merged
            update_fields.append('metadata')

        self.save(update_fields=update_fields)

    def mark_failed(self, exc_or_code, message=None, metadata=None) -> None:
        from apps.analysis.services import sanitize_ner_error_message
        from apps.meetings.formatting import wall_clock_duration_sec

        if isinstance(exc_or_code, BaseException):
            error_code = exc_or_code.__class__.__name__
            raw_message = message if message is not None else str(exc_or_code)
        else:
            error_code = str(exc_or_code or 'MEETING_CONTEXT_JOB_FAILED')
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
            from apps.meetings.formatting import format_duration_label
            merged['duration_label'] = format_duration_label(duration_sec)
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


class EntityEmbeddingRunJob(models.Model):
    """
    Operational state for a project-scoped EntitySummary embedding job.

    Distinct from EntitySummaryRunJob: this encodes local vectors, not LLM text.
    """

    class Status(models.TextChoices):
        QUEUED = 'queued', _('Queued')
        RUNNING = 'running', _('Running')
        SUCCEEDED = 'succeeded', _('Succeeded')
        FAILED = 'failed', _('Failed')

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    project = models.ForeignKey(
        'projects.Project',
        on_delete=models.CASCADE,
        related_name='entity_embedding_run_jobs',
    )
    requested_by = models.ForeignKey(
        'core.User',
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='requested_entity_embedding_run_jobs',
    )
    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.QUEUED,
    )
    embedding_model_id = models.TextField()
    embedding_model_revision = models.TextField()
    embedding_dimensions = models.PositiveIntegerField()
    embedding_normalization_version = models.TextField()
    embedding_input_prefix_policy = models.TextField()
    embedding_max_input_tokens = models.PositiveIntegerField()
    embedding_truncation_policy = models.TextField()
    embedding_pipeline_version = models.TextField()
    selected = models.PositiveIntegerField(default=0)
    embedded = models.PositiveIntegerField(default=0)
    skipped_current = models.PositiveIntegerField(default=0)
    failed = models.PositiveIntegerField(default=0)
    batches_total = models.PositiveIntegerField(default=0)
    batches_processed = models.PositiveIntegerField(default=0)
    batches_retried = models.PositiveIntegerField(default=0)
    error_code = models.TextField(blank=True)
    error_message = models.TextField(blank=True)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'entity_embedding_run_jobs'
        indexes = [
            models.Index(fields=['status', 'created_at'], name='eemb_job_status_created_idx'),
            models.Index(fields=['project', 'status'], name='eemb_job_project_status_idx'),
            models.Index(fields=['requested_by', 'created_at'], name='eemb_job_requester_idx'),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['project'],
                condition=Q(status__in=['queued', 'running']),
                name='uniq_active_entity_embedding_job_per_project',
            ),
        ]

    def __str__(self) -> str:
        return f'EntityEmbeddingRunJob({self.status}) for {self.project_id}'

    @property
    def is_active(self) -> bool:
        return self.status in {self.Status.QUEUED, self.Status.RUNNING}

    def mark_running(self) -> None:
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

    def mark_succeeded(self, *, metadata=None, **counters) -> None:
        from apps.meetings.formatting import format_duration_label, wall_clock_duration_sec

        self.status = self.Status.SUCCEEDED
        self.completed_at = timezone.now()
        update_fields = ['status', 'completed_at', 'updated_at']
        for field in (
            'selected',
            'embedded',
            'skipped_current',
            'failed',
            'batches_total',
            'batches_processed',
            'batches_retried',
        ):
            if field in counters and counters[field] is not None:
                setattr(self, field, int(counters[field] or 0))
                update_fields.append(field)

        merged = {**(self.metadata or {})}
        if metadata:
            merged.update(metadata)
        duration_sec = wall_clock_duration_sec(self.started_at, self.completed_at)
        if duration_sec is not None:
            merged['duration_sec'] = duration_sec
            merged['duration_label'] = format_duration_label(duration_sec)
        if merged != (self.metadata or {}):
            self.metadata = merged
            update_fields.append('metadata')
        self.save(update_fields=update_fields)

    def mark_failed(self, exc_or_code, message=None, metadata=None, **counters) -> None:
        from apps.analysis.services import sanitize_ner_error_message
        from apps.meetings.formatting import format_duration_label, wall_clock_duration_sec

        if isinstance(exc_or_code, BaseException):
            error_code = exc_or_code.__class__.__name__
            raw_message = message if message is not None else str(exc_or_code)
        else:
            error_code = str(exc_or_code or 'ENTITY_EMBEDDING_JOB_FAILED')
            raw_message = message or error_code

        self.status = self.Status.FAILED
        self.completed_at = timezone.now()
        self.error_code = error_code
        self.error_message = sanitize_ner_error_message(raw_message)
        update_fields = [
            'status',
            'completed_at',
            'error_code',
            'error_message',
            'metadata',
            'updated_at',
        ]
        for field in (
            'selected',
            'embedded',
            'skipped_current',
            'failed',
            'batches_total',
            'batches_processed',
            'batches_retried',
        ):
            if field in counters and counters[field] is not None:
                setattr(self, field, int(counters[field] or 0))
                update_fields.append(field)

        merged = {**(self.metadata or {})}
        if metadata:
            merged.update(metadata)
        merged['raw_error_message'] = str(raw_message)[:2000]
        duration_sec = wall_clock_duration_sec(self.started_at, self.completed_at)
        if duration_sec is not None:
            merged['duration_sec'] = duration_sec
            merged['duration_label'] = format_duration_label(duration_sec)
        self.metadata = merged
        self.save(update_fields=update_fields)


class NerRunHistory(models.Model):
    """
    Compact summary of a superseded (non-active) NER run.

    Full EntityMention rows for superseded ML runs are hard-deleted after this
    summary is written. Gold and human-rejected mentions are not summarized here.
    """

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey(
        'meetings.Meeting',
        on_delete=models.CASCADE,
        related_name='ner_run_history',
    )
    run_at = models.DateTimeField()
    pipeline_version = models.TextField(blank=True)
    model_id = models.TextField(blank=True)
    mention_count = models.PositiveIntegerField(default=0)
    duration_sec = models.FloatField(null=True, blank=True)
    # 'superseded_by_reimport' | 'superseded_by_new_pipeline_version'
    reason = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'ner_run_history'
        indexes = [
            models.Index(fields=['meeting', '-run_at'], name='ner_hist_meeting_run_at_idx'),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['meeting', 'run_at', 'pipeline_version'],
                name='uniq_ner_run_history_meeting_run_pipe',
            ),
        ]

    def __str__(self) -> str:
        return f'NerRunHistory({self.pipeline_version or "?"} @ {self.run_at})'


class EntityMention(models.Model):
    """
    A specific occurrence (mention) of an entity in a meeting transcript.
    Stores both raw extraction data and pipeline metadata for quality control.
    """
    class AdjudicationStatus(models.TextChoices):
        DRAFT = 'draft', _('Draft')
        APPROVED = 'approved', _('Approved')
        CHANGED = 'changed', _('Changed')
        REJECTED = 'rejected', _('Rejected')
        MERGED = 'merged', _('Merged')

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey('meetings.Meeting', on_delete=models.CASCADE)
    meeting_speaker = models.ForeignKey(
        'meetings.MeetingSpeaker', on_delete=models.SET_NULL, null=True, blank=True
    )
    speaker_turn = models.ForeignKey(
        'diarization.SpeakerTurn', on_delete=models.SET_NULL, null=True, blank=True
    )
    entity = models.ForeignKey(
        EntityDictionary, on_delete=models.SET_NULL, null=True, blank=True,
        related_name='mentions'
    )
    start_s = models.FloatField(null=True, blank=True)
    end_s = models.FloatField(null=True, blank=True)
    mention_text = models.TextField()
    normalized_text = models.TextField()
    category = models.CharField(max_length=50, choices=EntityCategory.choices)
    # Pipeline provenance
    pipeline_version = models.TextField(blank=True)  # e.g. 'writer-v3.2'
    model_id = models.TextField(blank=True)           # e.g. 'qwen3-8b'
    confidence = models.FloatField(null=True, blank=True)
    # Annotation / adjudication
    annotation_source = models.TextField(default='llm_draft')
    # 'draft', 'approved', 'changed', 'rejected', 'merged'
    adjudication_status = models.CharField(
        max_length=20,
        choices=AdjudicationStatus.choices,
        default=AdjudicationStatus.DRAFT
    )
    needs_human_review = models.BooleanField(default=False)
    # Flag: was a pronoun/reference resolved to a specific entity name?
    coref_resolved = models.BooleanField(default=False)
    # Flag: is this mention expert-verified 'gold standard' data?
    is_gold = models.BooleanField(default=False)
    # LLM's guess for entity linking (used to automate dictionary matching)
    canonical_name_hint = models.TextField(blank=True)
    # Reasoning or text evidence justifying this specific extraction
    context_evidence = models.TextField(blank=True)
    # Full raw JSON response from the ML model for future-proofing
    raw_payload = models.JSONField(null=True, blank=True)
    created_by = models.ForeignKey(
        'core.User', on_delete=models.SET_NULL, null=True, blank=True
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        db_table = 'entity_mentions'
        indexes = [
            models.Index(fields=['meeting', 'needs_human_review'], name='mention_meeting_review_idx'),
            models.Index(fields=['adjudication_status'], name='mention_adjudication_idx'),
            models.Index(fields=['is_gold'], name='mention_is_gold_idx'),
        ]


class EntityMentionEvent(models.Model):
    """
    Append-only audit trail for model-created and human-edited entity mentions.
    Used by inline review history and bulk review workflows.
    """
    class EventType(models.TextChoices):
        CREATED_BY_MODEL = 'created_by_model', _('Created by Model')
        CREATED_BY_GOLD = 'created_by_gold', _('Created by Gold')
        APPROVED = 'approved', _('Approved')
        CHANGED = 'changed', _('Changed')
        REJECTED = 'rejected', _('Rejected')
        MERGED = 'merged', _('Merged')
        BULK_REVIEWED = 'bulk_reviewed', _('Bulk Reviewed')

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    mention = models.ForeignKey(
        EntityMention,
        on_delete=models.CASCADE,
        related_name='events',
    )
    actor_user = models.ForeignKey(
        'core.User', on_delete=models.SET_NULL, null=True, blank=True
    )
    # 'created_by_model', 'created_by_gold', 'approved', 'changed',
    # 'rejected', 'merged', 'bulk_reviewed'
    event_type = models.CharField(
        max_length=50,
        choices=EventType.choices
    )
    source = models.TextField(default='human')  # 'pipeline', 'human', 'admin', 'import'
    field_changes = models.JSONField(default=dict)
    metadata = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'entity_mention_events'


class EntitySummary(models.Model):
    """
    A summary of a specific speaker's position or information regarding a specific entity
    within a single meeting. Used for comparing opinions and finding contradictions.

    Cardinality v1 (ADR-009): one row per (meeting, meeting_speaker, entity).
    Postgres UNIQUE treats NULLs as distinct, so multiple speaker-less rows for the
    same entity remain possible after SET_NULL (rare).
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey('meetings.Meeting', on_delete=models.CASCADE)
    meeting_speaker = models.ForeignKey(
        'meetings.MeetingSpeaker', on_delete=models.SET_NULL, null=True, blank=True
    )
    entity = models.ForeignKey(EntityDictionary, on_delete=models.CASCADE)
    summary_text = models.TextField()
    # Type of information: closed set from src/contracts/entity_summary.py
    # requirement | current_state | proposal | problem | decision | evidence
    relation_type = models.TextField(blank=True)
    embedding = SqliteSafeVectorField(
        dimensions=EMBEDDING_VECTOR_DIMENSIONS,
        null=True,
        blank=True,
    )
    embedding_model_id = models.TextField(blank=True)
    embedding_model_revision = models.TextField(blank=True)
    embedding_dimensions = models.PositiveIntegerField(null=True, blank=True)
    embedding_normalization_version = models.TextField(blank=True)
    embedding_input_prefix_policy = models.TextField(blank=True)
    embedding_max_input_tokens = models.PositiveIntegerField(null=True, blank=True)
    embedding_truncation_policy = models.TextField(blank=True)
    embedding_source_text_hash = models.TextField(blank=True)
    embedding_model_input_hash = models.TextField(blank=True)
    embedding_input_truncated = models.BooleanField(null=True, blank=True)
    embedding_source_token_count = models.PositiveIntegerField(null=True, blank=True)
    embedding_pipeline_version = models.TextField(blank=True)
    embedded_at = models.DateTimeField(null=True, blank=True)
    # Provenance: list of references to speaker_turns, transcript_segments, or time intervals
    # that were used to generate this summary.
    source_refs = models.JSONField(default=list)

    class Meta:
        db_table = 'entity_summaries'
        indexes = [
            models.Index(
                fields=['embedding_model_id', 'embedding_model_revision'],
                name='esum_embed_model_idx',
            ),
            models.Index(
                fields=['embedding_pipeline_version'],
                name='esum_embed_pipe_idx',
            ),
            models.Index(
                fields=['embedded_at'],
                name='esum_embed_missing_idx',
                condition=Q(embedding__isnull=True),
            ),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['meeting', 'meeting_speaker', 'entity'],
                name='entity_summary_meeting_speaker_entity_uniq',
            ),
        ]


class MeetingSummary(models.Model):
    """
    Production meeting context (ADR-009 / ADR-016). Not a speaker position.

    Cardinality: one current row per meeting. Stub rows
    (model_name=deterministic-w4-mvp) are not gate-eligible.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey(
        'meetings.Meeting',
        on_delete=models.CASCADE,
        related_name='meeting_summaries',
    )
    summary_text = models.TextField()
    purpose = models.TextField(blank=True)
    workstreams = models.JSONField(default=list)
    decisions_or_outcomes = models.JSONField(default=list)
    central_domain_terms = models.JSONField(default=list)
    incidental_terms = models.JSONField(default=list)
    source_refs = models.JSONField(default=list)
    model_name = models.TextField(blank=True)
    prompt_version = models.TextField(blank=True)
    pipeline_version = models.TextField(blank=True)
    prompt_metadata = models.JSONField(default=dict)
    transcript_input_hash = models.TextField(blank=True)
    context_source_text_hash = models.TextField(blank=True)
    generated_at = models.DateTimeField(null=True, blank=True)
    is_stale = models.BooleanField(default=False)
    stale_at = models.DateTimeField(null=True, blank=True)
    embedding = SqliteSafeVectorField(
        dimensions=EMBEDDING_VECTOR_DIMENSIONS,
        null=True,
        blank=True,
    )
    embedding_model_id = models.TextField(blank=True)
    embedding_model_revision = models.TextField(blank=True)
    embedding_dimensions = models.PositiveIntegerField(null=True, blank=True)
    embedding_normalization_version = models.TextField(blank=True)
    embedding_input_prefix_policy = models.TextField(blank=True)
    embedding_max_input_tokens = models.PositiveIntegerField(null=True, blank=True)
    embedding_truncation_policy = models.TextField(blank=True)
    embedding_source_text_hash = models.TextField(blank=True)
    embedding_model_input_hash = models.TextField(blank=True)
    embedding_input_truncated = models.BooleanField(null=True, blank=True)
    embedding_source_token_count = models.PositiveIntegerField(null=True, blank=True)
    embedding_pipeline_version = models.TextField(blank=True)
    embedded_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        db_table = 'meeting_summaries'
        indexes = [
            models.Index(
                fields=['pipeline_version', 'is_stale'],
                name='msum_pipe_stale_idx',
            ),
            models.Index(
                fields=['embedded_at'],
                name='msum_embed_missing_idx',
                condition=Q(embedding__isnull=True),
            ),
            models.Index(
                fields=['embedding_pipeline_version'],
                name='msum_embed_pipe_idx',
            ),
        ]
        constraints = [
            models.UniqueConstraint(
                fields=['meeting'],
                name='uniq_meeting_summary_per_meeting',
            ),
        ]

    def __str__(self) -> str:
        return f'MeetingSummary({self.meeting_id})'


class ContradictionCandidate(models.Model):
    """
    Pairs of summaries for the same entity that the system identifies as potentially
    contradictory or divergent.

    Published stub from the 0.1.0 schema. Retrieval, verifier, and review workflow
    fields are not part of this tree.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    entity = models.ForeignKey(EntityDictionary, on_delete=models.CASCADE)
    left_summary = models.ForeignKey(
        EntitySummary, on_delete=models.CASCADE, related_name='left_contradictions'
    )
    right_summary = models.ForeignKey(
        EntitySummary, on_delete=models.CASCADE, related_name='right_contradictions'
    )
    cosine_distance = models.FloatField(null=True, blank=True)
    status = models.TextField(default='candidate')
    llm_verdict = models.TextField(blank=True)
    analyst_comment = models.TextField(blank=True)

    class Meta:
        db_table = 'contradiction_candidates'

