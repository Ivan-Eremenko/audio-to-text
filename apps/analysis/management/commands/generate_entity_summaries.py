"""Generate EntitySummary rows for a meeting via LM Studio structured output."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from apps.analysis.entity_summary_export import (
    DEFAULT_ENTITY_SUMMARY_CATEGORIES,
    parse_entity_summary_categories_arg,
)
from apps.analysis.entity_summary_pipeline import run_meeting_entity_summaries
from apps.meetings.models import Meeting


class Command(BaseCommand):
    help = (
        "Export meeting speaker–entity triples, call LM Studio to generate "
        "EntitySummary rows, validate the response, and optionally apply."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--meeting",
            required=True,
            help="Meeting UUID to summarize.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Export + LLM + validate + report only (default when --apply is omitted).",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Write EntitySummary rows after successful validation.",
        )
        parser.add_argument(
            "--include-unreviewed",
            action="store_true",
            help="Include mentions with needs_human_review=True (default: reviewed only).",
        )
        parser.add_argument(
            "--model",
            default="",
            help="LM Studio model id (default: ENTITY_SUMMARY_MODEL or first READY model).",
        )
        parser.add_argument(
            "--chunk-size",
            type=int,
            default=1,
            help="Speaker-entity groups per LLM request (default: 1).",
        )
        parser.add_argument(
            "--categories",
            default=",".join(DEFAULT_ENTITY_SUMMARY_CATEGORIES),
            help=(
                "Comma-separated entity categories to summarize "
                f"(default: {','.join(DEFAULT_ENTITY_SUMMARY_CATEGORIES)}). "
                "Use 'all' for the full taxonomy."
            ),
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

        try:
            categories = parse_entity_summary_categories_arg(
                options.get("categories") or ""
            )
        except ValueError as exc:
            raise CommandError(str(exc)) from exc

        model = (options.get("model") or "").strip() or None
        result = run_meeting_entity_summaries(
            meeting,
            apply=do_apply,
            dry_run=None if do_apply else True,
            include_unreviewed=bool(options.get("include_unreviewed")),
            chunk_size=int(options["chunk_size"]),
            categories=categories,
            model=model,
        )

        mode = "apply" if do_apply else "dry-run"
        if not result.ok:
            self.stderr.write(
                self.style.ERROR(
                    f"[{mode}] FAILED triples={result.triple_count} "
                    f"chunks={result.chunk_count} model={result.model_id!r} "
                    f"error={result.error}"
                )
            )
            for issue in result.issues:
                self.stderr.write(f"  - {issue}")
            raise CommandError(result.error or "entity summary generation failed")

        self.stdout.write(
            self.style.SUCCESS(
                f"[{mode}] ok triples={result.triple_count} chunks={result.chunk_count} "
                f"created={result.created} model={result.model_id!r}"
            )
        )
