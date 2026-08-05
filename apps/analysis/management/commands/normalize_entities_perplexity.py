"""Normalize EntityDictionary names for a meeting via Cursor Agent CLI."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from apps.analysis.entity_normalize_pipeline import run_meeting_entity_normalize
from apps.meetings.models import Meeting
from src.llm.providers.cursor_cli_provider import cursor_cli_available


class Command(BaseCommand):
    help = (
        "Export meeting entities, call Cursor Agent CLI to normalize names, "
        "validate the response, and optionally apply rename/merge to EntityDictionary."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--meeting",
            required=True,
            help="Meeting UUID to normalize.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Export + API + validate + report only (default when --apply is omitted).",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Write rename/merge to EntityDictionary after successful validation.",
        )
        parser.add_argument(
            "--scope",
            default="non_rejected",
            choices=["non_rejected", "approved_or_changed"],
            help="Mention filter for export (default: non_rejected).",
        )
        parser.add_argument(
            "--chunk-size",
            type=int,
            default=30,
            help="Entities per Cursor CLI request (default: 30).",
        )

    def handle(self, *args, **options):
        meeting_id = (options.get("meeting") or "").strip()
        do_apply = bool(options.get("apply"))
        dry_run_flag = bool(options.get("dry_run"))
        if do_apply and dry_run_flag:
            raise CommandError("Pass either --apply or --dry-run, not both.")

        if not cursor_cli_available():
            raise CommandError(
                "Cursor Agent CLI not found. Install: "
                "curl https://cursor.com/install -fsS | bash "
                "and ensure ~/.local/bin is on PATH."
            )

        meeting = Meeting.objects.filter(id=meeting_id).select_related("project").first()
        if meeting is None:
            raise CommandError(f"Meeting not found: {meeting_id}")

        result = run_meeting_entity_normalize(
            meeting,
            apply=do_apply,
            dry_run=None if do_apply else True,
            scope=options["scope"],
            chunk_size=int(options["chunk_size"]),
        )

        mode = "apply" if do_apply else "dry-run"
        if not result.ok:
            self.stderr.write(
                self.style.ERROR(
                    f"[{mode}] FAILED entities={result.entity_count} "
                    f"chunks={result.chunk_count} error={result.error}"
                )
            )
            for issue in result.issues:
                self.stderr.write(f"  - {issue}")
            raise CommandError(result.error or "normalize failed")

        renamed = result.renamed
        merged = result.merged
        self.stdout.write(
            self.style.SUCCESS(
                f"[{mode}] ok entities={result.entity_count} chunks={result.chunk_count} "
                f"renamed={renamed} merged={merged}"
            )
        )
        if result.apply:
            for change in result.apply.changes:
                self.stdout.write(
                    f"  {change.action}: {change.old_name!r} -> {change.new_name!r} "
                    f"({change.source_id}"
                    + (f" => {change.target_id}" if change.target_id else "")
                    + ")"
                )
