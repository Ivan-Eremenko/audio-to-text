"""Re-embed existing MeetingSummary rows without calling the meeting-context LLM."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from apps.analysis.meeting_context_embed import embed_meeting_summary
from apps.analysis.models import MeetingSummary
from apps.meetings.models import Meeting
from apps.projects.models import Project
from src.contracts.meeting_context import MEETING_CONTEXT_STUB_MODEL_NAME
from src.embeddings.cohort import load_meeting_context_embedding_cohort
from src.embeddings.fake import FakeEmbeddingProvider
from src.embeddings.provider import SentenceTransformerEmbeddingProvider


class Command(BaseCommand):
    help = (
        "Retry topic embeddings for stored MeetingSummary rows. Does not call "
        "the meeting-context LLM. Hash/cohort matches skip (idempotent)."
    )

    def add_arguments(self, parser):
        parser.add_argument("--project", help="Project UUID.")
        parser.add_argument("--meeting", help="Single meeting UUID.")
        parser.add_argument(
            "--limit",
            type=int,
            default=0,
            help="Max rows to consider (0 = no limit).",
        )
        parser.add_argument(
            "--encoder",
            choices=("production", "fake"),
            default="production",
            help="Embedding backend. fake is for tests.",
        )
        parser.add_argument("--dry-run", action="store_true")
        parser.add_argument("--json", action="store_true")

    def handle(self, *args, **options):
        if connection.vendor != "postgresql":
            raise CommandError(
                "reembed_meeting_contexts requires PostgreSQL/pgvector "
                f"(vendor={connection.vendor})."
            )
        qs = MeetingSummary.objects.select_related("meeting").order_by("meeting_id", "id")
        if options.get("meeting"):
            meeting = Meeting.objects.filter(pk=options["meeting"]).first()
            if meeting is None:
                raise CommandError(f"Meeting not found: {options['meeting']}")
            qs = qs.filter(meeting=meeting)
        elif options.get("project"):
            project = Project.objects.filter(pk=options["project"]).first()
            if project is None:
                raise CommandError(f"Project not found: {options['project']}")
            qs = qs.filter(meeting__project=project)
        qs = qs.exclude(model_name=MEETING_CONTEXT_STUB_MODEL_NAME)
        limit = int(options.get("limit") or 0)
        if limit > 0:
            qs = qs[:limit]

        cohort = load_meeting_context_embedding_cohort()
        if options["encoder"] == "fake":
            provider = FakeEmbeddingProvider()
        else:
            provider = SentenceTransformerEmbeddingProvider(cohort)

        considered = 0
        skipped = 0
        embedded = 0
        failed = 0
        for row in qs:
            considered += 1
            if options["dry_run"]:
                skipped += 1
                continue
            try:
                result = embed_meeting_summary(row, provider=provider, cohort=cohort)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                self.stderr.write(f"{row.meeting_id}: {exc}")
                continue
            if result.skipped_current:
                skipped += 1
            elif result.embedded:
                embedded += 1
        payload = {
            "considered": considered,
            "skipped_current": skipped,
            "embedded": embedded,
            "failed": failed,
            "dry_run": bool(options["dry_run"]),
            "cohort_id": cohort.cohort_id,
            "pipeline_version": cohort.pipeline_version,
        }
        if options["json"]:
            import json

            self.stdout.write(json.dumps(payload, sort_keys=True))
            return
        self.stdout.write(
            "reembed_meeting_contexts "
            f"considered={considered} skipped={skipped} "
            f"embedded={embedded} failed={failed} dry_run={payload['dry_run']}"
        )
        if failed:
            raise CommandError(f"{failed} meeting context re-embeds failed")
