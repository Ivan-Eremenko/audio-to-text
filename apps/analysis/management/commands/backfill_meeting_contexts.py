"""Enqueue meeting-scoped MeetingSummary context jobs (no synchronous LLM)."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from apps.analysis.meeting_context_jobs import (
    MeetingContextEnqueueDisabled,
    create_queued_meeting_context_job_for_meeting,
)
from apps.analysis.meeting_context_read import project_meeting_context_coverage
from apps.meetings.models import Meeting
from apps.projects.models import Project
from apps.diarization.models import SpeakerTurn


class Command(BaseCommand):
    help = (
        "Create or reuse MeetingSummaryRunJob rows for meetings that have speaker "
        "turns. Does not call the LLM unless you also run the worker. "
        "Use --dry-run to print coverage only."
    )

    def add_arguments(self, parser):
        parser.add_argument("--project", help="Project UUID. Omit to enqueue every project.")
        parser.add_argument("--meeting", help="Single meeting UUID.")
        parser.add_argument(
            "--limit",
            type=int,
            default=0,
            help="Max meetings to enqueue (0 = no limit).",
        )
        parser.add_argument("--dry-run", action="store_true")

    def handle(self, *args, **options):
        if options["meeting"]:
            meetings = Meeting.objects.filter(pk=options["meeting"])
            if not meetings.exists():
                raise CommandError(f"Meeting not found: {options['meeting']}")
        else:
            qs = Meeting.objects.order_by("created_at", "id")
            if options["project"]:
                project = Project.objects.filter(pk=options["project"]).first()
                if project is None:
                    raise CommandError(f"Project not found: {options['project']}")
                qs = qs.filter(project=project)
                coverage = project_meeting_context_coverage(project)
                self.stdout.write(
                    f"{project.id} {project.name}: eligible={coverage['eligible']} "
                    f"total={coverage['total_meetings']} "
                    f"ratio={float(coverage.get('eligible_ratio') or 0.0):.3f} "
                    f"missing={coverage['missing']} stale={coverage['stale']} "
                    f"stub_only={coverage['stub_only']} unembedded={coverage['unembedded']} "
                    f"coverage_gate={'pass' if (coverage.get('coverage_gate') or {}).get('passed') else 'fail'} "
                    f"mode={coverage.get('mode') or '-'} "
                    f"gate_enabled={coverage.get('gate_enabled')}"
                )
            meetings = qs

        meeting_ids_with_turns = set(
            SpeakerTurn.objects.filter(meeting__in=meetings).values_list(
                "meeting_id", flat=True
            )
        )
        created = 0
        reused = 0
        skipped = 0
        seen = 0
        for meeting in meetings:
            if meeting.id not in meeting_ids_with_turns:
                continue
            seen += 1
            if options["limit"] and (created + reused) >= int(options["limit"]):
                break
            if options["dry_run"]:
                self.stdout.write(f"dry-run {meeting.id} {meeting.title}")
                continue
            try:
                _job, was_created = create_queued_meeting_context_job_for_meeting(
                    meeting,
                    requested_by=None,
                    metadata={"source": "backfill_meeting_contexts"},
                )
            except MeetingContextEnqueueDisabled as exc:
                skipped += 1
                self.stderr.write(self.style.WARNING(f"blocked {meeting.id}: {exc}"))
                continue
            if was_created:
                created += 1
            else:
                reused += 1

        if options["dry_run"]:
            self.stdout.write(self.style.NOTICE(f"Dry-run: {seen} meetings with turns."))
            return
        self.stdout.write(
            self.style.NOTICE(
                f"Enqueue: created={created} reused={reused} skipped={skipped}"
            )
        )
