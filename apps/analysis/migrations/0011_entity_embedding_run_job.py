# Generated-style migration for EntityEmbeddingRunJob.

import django.db.models.deletion
import uuid
from django.conf import settings
from django.db import migrations, models


class Migration(migrations.Migration):
    dependencies = [
        ("analysis", "0010_entity_summary_pgvector"),
        ("projects", "0001_initial"),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.CreateModel(
            name="EntityEmbeddingRunJob",
            fields=[
                ("id", models.UUIDField(default=uuid.uuid4, editable=False, primary_key=True, serialize=False)),
                (
                    "status",
                    models.CharField(
                        choices=[
                            ("queued", "Queued"),
                            ("running", "Running"),
                            ("succeeded", "Succeeded"),
                            ("failed", "Failed"),
                        ],
                        default="queued",
                        max_length=20,
                    ),
                ),
                ("embedding_model_id", models.TextField()),
                ("embedding_model_revision", models.TextField()),
                ("embedding_dimensions", models.PositiveIntegerField()),
                ("embedding_normalization_version", models.TextField()),
                ("embedding_input_prefix_policy", models.TextField()),
                ("embedding_max_input_tokens", models.PositiveIntegerField()),
                ("embedding_truncation_policy", models.TextField()),
                ("embedding_pipeline_version", models.TextField()),
                ("selected", models.PositiveIntegerField(default=0)),
                ("embedded", models.PositiveIntegerField(default=0)),
                ("skipped_current", models.PositiveIntegerField(default=0)),
                ("failed", models.PositiveIntegerField(default=0)),
                ("batches_total", models.PositiveIntegerField(default=0)),
                ("batches_processed", models.PositiveIntegerField(default=0)),
                ("batches_retried", models.PositiveIntegerField(default=0)),
                ("error_code", models.TextField(blank=True)),
                ("error_message", models.TextField(blank=True)),
                ("metadata", models.JSONField(default=dict)),
                ("created_at", models.DateTimeField(auto_now_add=True)),
                ("started_at", models.DateTimeField(blank=True, null=True)),
                ("completed_at", models.DateTimeField(blank=True, null=True)),
                ("updated_at", models.DateTimeField(auto_now=True)),
                (
                    "project",
                    models.ForeignKey(
                        on_delete=django.db.models.deletion.CASCADE,
                        related_name="entity_embedding_run_jobs",
                        to="projects.project",
                    ),
                ),
                (
                    "requested_by",
                    models.ForeignKey(
                        blank=True,
                        null=True,
                        on_delete=django.db.models.deletion.SET_NULL,
                        related_name="requested_entity_embedding_run_jobs",
                        to=settings.AUTH_USER_MODEL,
                    ),
                ),
            ],
            options={
                "db_table": "entity_embedding_run_jobs",
                "indexes": [
                    models.Index(fields=["status", "created_at"], name="eemb_job_status_created_idx"),
                    models.Index(fields=["project", "status"], name="eemb_job_project_status_idx"),
                    models.Index(fields=["requested_by", "created_at"], name="eemb_job_requester_idx"),
                ],
                "constraints": [
                    models.UniqueConstraint(
                        condition=models.Q(("status__in", ["queued", "running"])),
                        fields=("project",),
                        name="uniq_active_entity_embedding_job_per_project",
                    )
                ],
            },
        ),
    ]
