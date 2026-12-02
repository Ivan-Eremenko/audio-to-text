"""Local management command: claim and execute queued EntitySummaryRunJob rows."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from apps.analysis.entity_summary_job_runner import (
    claim_next_queued_job,
    execute_claimed_entity_summary_job,
)


class Command(BaseCommand):
    help = (
        "One-shot operator fallback: claim queued EntitySummaryRunJob rows and "
        "execute LM Studio EntitySummary. Requires --once. Prefer "
        "`run_db_job_worker` as the supervised daemon; stop it before using "
        "this command so two consumers do not compete."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--once",
            action="store_true",
            help="Claim and execute up to --limit jobs, then exit (required for MVP).",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=1,
            help="Maximum number of queued jobs to process in this invocation (default: 1).",
        )

    def handle(self, *args, **options):
        if not options["once"]:
            raise CommandError(
                "MVP runner requires --once (no long-running daemon loop yet)."
            )

        limit = options["limit"]
        if limit < 1:
            raise CommandError("--limit must be >= 1.")

        claimed = 0
        succeeded = 0
        failed = 0

        for _ in range(limit):
            job = claim_next_queued_job()
            if job is None:
                break
            claimed += 1
            meeting = job.meeting
            self.stdout.write(
                f"Claimed job {job.id} for meeting {meeting.id} ({meeting.title})"
            )
            ok, job = execute_claimed_entity_summary_job(job)
            if ok:
                succeeded += 1
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Job {job.id} succeeded: summaries={job.summaries_created} "
                        f"chunks={job.chunks_processed}/{job.chunks_total} "
                        f"status={job.status}"
                    )
                )
            else:
                failed += 1
                self.stdout.write(
                    self.style.ERROR(
                        f"Job {job.id} failed: code={job.error_code} "
                        f"message={job.error_message}"
                    )
                )

        if claimed == 0:
            self.stdout.write("No queued EntitySummary jobs found.")
            return

        self.stdout.write(
            self.style.NOTICE(
                f"Summary: claimed={claimed} succeeded={succeeded} failed={failed}"
            )
        )
