"""Diagnose pgvector, cohort coverage, truncation, and HNSW readiness."""

from __future__ import annotations

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from apps.analysis.entity_embedding_jobs import disabled_project_ids, enqueue_block_reason
from apps.analysis.entity_embedding_read import project_embedding_coverage
from apps.analysis.models import EntitySummary
from apps.projects.models import Project
from src.embeddings.cohort import EMBEDDING_VECTOR_DIMENSIONS, load_production_embedding_cohort


HNSW_INDEX_NAME = "entity_summaries_embedding_hnsw_idx"


class Command(BaseCommand):
    help = (
        "Report pgvector extension, EntitySummary vector column, production "
        "cohort coverage, kill-switch, truncation, and HNSW index state."
    )

    def add_arguments(self, parser):
        parser.add_argument("--project", help="Limit coverage to one project UUID.")

    def handle(self, *args, **options):
        vendor = connection.vendor
        self.stdout.write(f"database vendor: {vendor}")
        if vendor != "postgresql":
            raise CommandError(
                "diagnose_entity_summary_embeddings requires PostgreSQL/pgvector "
                f"(vendor={vendor}). SQLite cannot store production vectors."
            )

        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT extversion FROM pg_extension WHERE extname = %s",
                ["vector"],
            )
            row = cursor.fetchone()
            if row is None:
                raise CommandError("pgvector extension is not installed")
            self.stdout.write(f"pgvector extension: {row[0]}")
            cursor.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                WHERE c.relname = %s AND a.attname = %s AND a.attnum > 0
                """,
                ["entity_summaries", "embedding"],
            )
            col = cursor.fetchone()
            self.stdout.write(f"entity_summaries.embedding type: {col[0] if col else 'missing'}")
            cursor.execute(
                "SELECT indexname FROM pg_indexes WHERE indexname = %s",
                [HNSW_INDEX_NAME],
            )
            hnsw = cursor.fetchone()
            self.stdout.write(
                f"HNSW index {HNSW_INDEX_NAME}: "
                + ("present" if hnsw else "absent (exact scan; enable via command when needed)")
            )

        try:
            cohort = load_production_embedding_cohort()
        except Exception as exc:  # noqa: BLE001
            raise CommandError(str(exc)) from exc

        self.stdout.write(f"production cohort: {cohort.cohort_id}")
        self.stdout.write(f"model: {cohort.model_id}@{cohort.model_revision}")
        self.stdout.write(
            f"dimensions={cohort.dimensions} prefix={cohort.input_prefix_policy} "
            f"max_tokens={cohort.max_input_tokens} enqueue_enabled={cohort.enqueue_enabled}"
        )
        if cohort.dimensions != EMBEDDING_VECTOR_DIMENSIONS:
            raise CommandError("cohort dimensions do not match VectorField")

        blocked = disabled_project_ids()
        self.stdout.write(
            "kill-switch projects: " + (", ".join(sorted(blocked)) if blocked else "(none)")
        )

        qs = Project.objects.order_by("name")
        if options["project"]:
            qs = qs.filter(pk=options["project"])
            if not qs.exists():
                raise CommandError(f"Project not found: {options['project']}")

        truncated = EntitySummary.objects.filter(embedding_input_truncated=True).count()
        self.stdout.write(f"truncated embedding inputs: {truncated}")

        totals = {"total": 0, "current": 0, "missing": 0, "stale": 0}
        for project in qs:
            coverage = project_embedding_coverage(project, cohort=cohort)
            reason = enqueue_block_reason(project, cohort)
            mark = f" blocked={reason}" if reason else ""
            self.stdout.write(
                f"  {project.id} {project.name}: current={coverage['current']}/"
                f"{coverage['total']} missing={coverage['missing']} "
                f"stale={coverage['stale']}{mark}"
            )
            for key in totals:
                totals[key] += coverage[key]

        self.stdout.write(
            self.style.NOTICE(
                "Coverage: "
                f"current={totals['current']} missing={totals['missing']} "
                f"stale={totals['stale']} total={totals['total']}"
            )
        )
        min_rows = int(settings.ENTITY_EMBEDDING_HNSW_MIN_ROWS)
        budget = int(settings.ENTITY_EMBEDDING_EXACT_SCAN_P95_MS)
        self.stdout.write(
            f"HNSW readiness: enable when current vectors >= {min_rows} and "
            f"EXPLAIN (ANALYZE, BUFFERS) p95 exceeds {budget}ms."
        )
        if totals["total"] and totals["current"] == totals["total"]:
            self.stdout.write(self.style.SUCCESS("Acceptance: 100% current embeddings."))
        elif totals["missing"] or totals["stale"]:
            self.stdout.write(
                self.style.WARNING(
                    "Acceptance: not ready for retrieval until missing/stale are "
                    "embedded or explicitly excluded."
                )
            )
