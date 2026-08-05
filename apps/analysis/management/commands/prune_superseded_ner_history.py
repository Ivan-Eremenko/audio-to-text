"""Materialize NerRunHistory from soft-superseded mentions, then prune them."""

from __future__ import annotations

from django.core.management.base import BaseCommand

from apps.analysis.services import run_prune_superseded_ner_history
from apps.meetings.models import Meeting


class Command(BaseCommand):
    help = (
        "Materialize NerRunHistory from soft-superseded EntityMention rows, "
        "hard-delete those mentions, and remove orphan EntityDictionary entries."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--meeting-id",
            type=str,
            default="",
            help="Limit prune to a single meeting UUID (default: all meetings).",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Report counts without writing or deleting.",
        )

    def handle(self, *args, **options):
        meeting_id = (options.get("meeting_id") or "").strip()
        dry_run = bool(options.get("dry_run"))

        meetings = None
        if meeting_id:
            meetings = Meeting.objects.filter(id=meeting_id)

        result = run_prune_superseded_ner_history(meetings=meetings, dry_run=dry_run)
        mode = "dry-run" if dry_run else "applied"
        self.stdout.write(
            self.style.SUCCESS(
                f"[{mode}] meetings={result['meetings_touched']} "
                f"history_rows={result['history_rows']} "
                f"mentions_deleted={result['mentions_deleted']} "
                f"orphans_deleted={result['orphans_deleted']}"
            )
        )
