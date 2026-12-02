"""Local management command: claim and execute queued AsrRunJob rows."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from apps.meetings.asr_job_runner import (
    claim_next_queued_job,
    execute_claimed_asr_job,
)
from apps.meetings.models import Meeting


class Command(BaseCommand):
    help = (
        "One-shot operator fallback: claim queued AsrRunJob rows and execute ASR "
        "via asr_executor. Requires full ML env (requirements.txt). Requires "
        "--once. Prefer `run_db_job_worker` as the supervised daemon; stop it "
        "before using this command so two consumers do not compete."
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
        parser.add_argument(
            "--meeting",
            type=str,
            default="",
            help="Optional meeting UUID to claim from (only that meeting's queue).",
        )

    def handle(self, *args, **options):
        if not options["once"]:
            raise CommandError(
                "MVP runner requires --once (no long-running daemon loop yet)."
            )

        limit = options["limit"]
        if limit < 1:
            raise CommandError("--limit must be >= 1.")

        meeting = None
        meeting_id = (options.get("meeting") or "").strip()
        if meeting_id:
            try:
                meeting = Meeting.objects.get(pk=meeting_id)
            except Meeting.DoesNotExist as exc:
                raise CommandError(f"Meeting {meeting_id} not found.") from exc

        claimed = 0
        succeeded = 0
        failed = 0

        for _ in range(limit):
            job = claim_next_queued_job(meeting=meeting)
            if job is None:
                break
            claimed += 1
            meeting_obj = job.meeting
            self.stdout.write(
                f"Claimed job {job.id} for meeting {meeting_obj.id} ({meeting_obj.title})"
            )
            ok, job = execute_claimed_asr_job(job)
            if ok:
                succeeded += 1
                model = (job.metadata or {}).get("asr_model", "")
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Job {job.id} succeeded: model={model} status={job.status}"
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
            self.stdout.write("No queued ASR jobs found.")
            return

        self.stdout.write(
            self.style.NOTICE(
                f"Summary: claimed={claimed} succeeded={succeeded} failed={failed}"
            )
        )
