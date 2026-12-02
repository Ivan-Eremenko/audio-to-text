"""Enable pgvector and replace EntitySummary.embedding JSON placeholder."""

from django.db import migrations, models
from pgvector.django import VectorExtension

from apps.analysis.fields import SqliteSafeVectorField


def _fail_if_placeholder_has_data(apps, schema_editor):
    EntitySummary = apps.get_model("analysis", "EntitySummary")
    nonempty = EntitySummary.objects.exclude(embedding__isnull=True).count()
    if nonempty:
        raise RuntimeError(
            "Refusing to convert EntitySummary.embedding to pgvector: "
            f"{nonempty} row(s) have non-NULL JSON placeholder values. "
            "Clear or back up those rows, then re-run migrate. Existing JSON "
            "vectors are not converted."
        )


def _require_vector_extension(apps, schema_editor):
    if schema_editor.connection.vendor != "postgresql":
        return
    with schema_editor.connection.cursor() as cursor:
        cursor.execute("SELECT 1 FROM pg_extension WHERE extname = %s", ["vector"])
        if cursor.fetchone() is None:
            raise RuntimeError(
                "pgvector extension is not available after VectorExtension(). "
                "Use the pgvector/pgvector:pg16 image (see compose.yaml) and "
                "ensure the database role can CREATE EXTENSION vector."
            )


class Migration(migrations.Migration):
    dependencies = [
        ("analysis", "0009_entity_summary_run_job"),
    ]

    operations = [
        VectorExtension(),
        migrations.RunPython(_require_vector_extension, migrations.RunPython.noop),
        migrations.RunPython(_fail_if_placeholder_has_data, migrations.RunPython.noop),
        migrations.RemoveField(
            model_name="entitysummary",
            name="embedding",
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding",
            field=SqliteSafeVectorField(blank=True, dimensions=1024, null=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_model_id",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_model_revision",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_dimensions",
            field=models.PositiveIntegerField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_normalization_version",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_input_prefix_policy",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_max_input_tokens",
            field=models.PositiveIntegerField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_truncation_policy",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_source_text_hash",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_model_input_hash",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_input_truncated",
            field=models.BooleanField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_source_token_count",
            field=models.PositiveIntegerField(blank=True, null=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedding_pipeline_version",
            field=models.TextField(blank=True),
        ),
        migrations.AddField(
            model_name="entitysummary",
            name="embedded_at",
            field=models.DateTimeField(blank=True, null=True),
        ),
        migrations.AddIndex(
            model_name="entitysummary",
            index=models.Index(
                fields=["embedding_model_id", "embedding_model_revision"],
                name="esum_embed_model_idx",
            ),
        ),
        migrations.AddIndex(
            model_name="entitysummary",
            index=models.Index(
                fields=["embedding_pipeline_version"],
                name="esum_embed_pipe_idx",
            ),
        ),
        migrations.AddIndex(
            model_name="entitysummary",
            index=models.Index(
                condition=models.Q(embedding__isnull=True),
                fields=["embedded_at"],
                name="esum_embed_missing_idx",
            ),
        ),
    ]
