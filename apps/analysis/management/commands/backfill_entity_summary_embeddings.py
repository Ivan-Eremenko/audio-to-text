"""Enqueue project-scoped EntitySummary embedding jobs (no synchronous encode)."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from apps.analysis.entity_embedding_jobs import (
    EmbeddingEnqueueDisabled,
    create_queued_entity_embedding_job_for_project,
)
from apps.analysis.entity_embedding_read import project_embedding_coverage
from apps.projects.models import Project
from src.embeddings.cohort import load_embedding_cohort, load_production_embedding_cohort


class Command(BaseCommand):
    help = (
        "Create or reuse EntityEmbeddingRunJob rows for one project or all "
        "projects. Does not compute embeddings unless you also run the worker. "
        "Use --dry-run to print coverage only."
    )

    def add_arguments(self, parser):
        parser.add_argument("--project", help="Project UUID. Omit to enqueue every project.")
        parser.add_argument(
            "--cohort",
            default="",
            help="Registry cohort id (default: production cohort).",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=0,
            help="Max projects to enqueue when running globally (0 = no limit).",
        )
        parser.add_argument("--dry-run", action="store_true")
        parser.add_argument(
            "--enqueue-only",
            action="store_true",
            default=True,
            help="Only create jobs (default). Encoding is done by the worker.",
        )

    def handle(self, *args, **options):
        try:
            if options["cohort"]:
                cohort = load_embedding_cohort(options["cohort"])
            else:
                cohort = load_production_embedding_cohort()
        except Exception as exc:  # noqa: BLE001
            raise CommandError(str(exc)) from exc

        qs = Project.objects.order_by("created_at", "id")
        if options["project"]:
            qs = qs.filter(pk=options["project"])
            if not qs.exists():
                raise CommandError(f"Project not found: {options['project']}")
        limit = int(options["limit"] or 0)
        if limit > 0:
            qs = qs[:limit]

        created = 0
        reused = 0
        skipped = 0
        for project in qs:
            coverage = project_embedding_coverage(project, cohort=cohort)
            self.stdout.write(
                f"{project.id} {project.name}: total={coverage['total']} "
                f"current={coverage['current']} missing={coverage['missing']} "
                f"stale={coverage['stale']}"
            )
            if options["dry_run"]:
                continue
            try:
                _job, was_created = create_queued_entity_embedding_job_for_project(
                    project,
                    requested_by=None,
                    cohort=cohort,
                    metadata={"source": "backfill_entity_summary_embeddings"},
                )
            except EmbeddingEnqueueDisabled as exc:
                skipped += 1
                self.stderr.write(self.style.WARNING(f"blocked {project.id}: {exc}"))
                continue
            if was_created:
                created += 1
            else:
                reused += 1

        if options["dry_run"]:
            self.stdout.write(self.style.NOTICE("Dry-run: no jobs created."))
            return
        self.stdout.write(
            self.style.NOTICE(
                f"Enqueue: created={created} reused={reused} skipped={skipped} "
                f"cohort={cohort.cohort_id}"
            )
        )
