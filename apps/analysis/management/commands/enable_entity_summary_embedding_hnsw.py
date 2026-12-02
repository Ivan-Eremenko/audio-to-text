"""Conditionally create cosine HNSW on entity_summaries.embedding."""

from __future__ import annotations

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from apps.analysis.models import EntitySummary

INDEX_NAME = "entity_summaries_embedding_hnsw_idx"


class Command(BaseCommand):
    help = (
        "Create entity_summaries_embedding_hnsw_idx USING hnsw (embedding "
        "vector_cosine_ops) when volume and --force/--allow-below-min justify it. "
        "Not applied by schema migrations."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            help="Create even if the row count is below ENTITY_EMBEDDING_HNSW_MIN_ROWS.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the SQL and current counts without creating the index.",
        )

    def handle(self, *args, **options):
        if connection.vendor != "postgresql":
            raise CommandError("HNSW requires PostgreSQL/pgvector.")

        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT indexname FROM pg_indexes WHERE indexname = %s",
                [INDEX_NAME],
            )
            if cursor.fetchone():
                self.stdout.write(f"{INDEX_NAME} already exists.")
                return

        total = EntitySummary.objects.exclude(embedding=None).count()
        min_rows = int(settings.ENTITY_EMBEDDING_HNSW_MIN_ROWS)
        sql = (
            f"CREATE INDEX {INDEX_NAME} ON entity_summaries "
            "USING hnsw (embedding vector_cosine_ops)"
        )
        self.stdout.write(f"non-null embeddings: {total}; min_rows={min_rows}")
        self.stdout.write(sql)
        if options["dry_run"]:
            return
        if total < min_rows and not options["force"]:
            raise CommandError(
                f"Refusing to build HNSW with {total} vectors < {min_rows}. "
                "Re-run with --force after EXPLAIN (ANALYZE, BUFFERS) shows "
                "exact scan above ENTITY_EMBEDDING_EXACT_SCAN_P95_MS, or wait "
                "until volume grows."
            )
        with connection.cursor() as cursor:
            cursor.execute(sql)
        self.stdout.write(self.style.SUCCESS(f"Created {INDEX_NAME}."))
