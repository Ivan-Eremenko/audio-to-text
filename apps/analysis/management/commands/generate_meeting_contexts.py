"""Generate MeetingSummary context rows via LM Studio map/reduce."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from apps.analysis.meeting_context_pipeline import run_meeting_context
from apps.meetings.models import Meeting


class Command(BaseCommand):
    help = (
        "Export speaker turns, map/reduce a meeting context via LM Studio, "
        "validate, and optionally apply + embed."
    )

    def add_arguments(self, parser):
        parser.add_argument("--meeting", required=True, help="Meeting UUID.")
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Export + LLM + validate only (default when --apply is omitted).",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Write MeetingSummary and topic embedding after validation.",
        )
        parser.add_argument(
            "--model",
            default="",
            help="LM Studio model id (default: MEETING_CONTEXT_MODEL / ENTITY_SUMMARY_MODEL / first READY).",
        )

    def handle(self, *args, **options):
        meeting_id = (options.get("meeting") or "").strip()
        do_apply = bool(options.get("apply"))
        dry_run_flag = bool(options.get("dry_run"))
        if do_apply and dry_run_flag:
            raise CommandError("Pass either --apply or --dry-run, not both.")

        meeting = Meeting.objects.filter(id=meeting_id).select_related("project").first()
        if meeting is None:
            raise CommandError(f"Meeting not found: {meeting_id}")

        model = (options.get("model") or "").strip() or None
        result = run_meeting_context(
            meeting,
            apply=do_apply,
            dry_run=None if do_apply else True,
            model=model,
        )
        mode = "apply" if do_apply else "dry-run"
        if not result.ok:
            self.stderr.write(
                self.style.ERROR(
                    f"[{mode}] FAILED turns={result.turn_count} "
                    f"chunks={result.chunk_count} model={result.model_id!r} "
                    f"stage={result.stage} error={result.error}"
                )
            )
            for issue in result.issues:
                self.stderr.write(f"  - {issue}")
            raise CommandError(result.error or "meeting context generation failed")

        self.stdout.write(
            self.style.SUCCESS(
                f"[{mode}] ok turns={result.turn_count} chunks={result.chunk_count} "
                f"hash_skip={result.hash_skip} embedded={result.embedded} "
                f"model={result.model_id!r}"
            )
        )
