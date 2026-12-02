"""Long-running consumer for queued ASR, NER, EntitySummary, and embedding jobs."""

from __future__ import annotations

import signal

from django.core.management.base import BaseCommand, CommandError
from django.db import connection

from apps.core.db_job_worker import (
    WorkerConfigError,
    WorkerLockError,
    WorkerRuntime,
    load_worker_settings,
    run_worker_loop,
)


class Command(BaseCommand):
    help = (
        "Run the supervised DB-job worker (ADR-012). Claims the globally oldest "
        "queued ASR, NER, EntitySummary, EntityEmbedding, or Contradiction job "
        "and executes it via existing runner modules. Default is a daemon loop. "
        "Requires PostgreSQL for the daemon (advisory lock). Full ML env is "
        "required to execute ASR/NER/EntitySummary/embedding/meeting-context work. "
        "prune_superseded_ner_history is not run here."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--once",
            action="store_true",
            help="Recover stale jobs, process at most one queued job, then exit.",
        )
        parser.add_argument(
            "--recover-stale-only",
            action="store_true",
            help="Mark stale running jobs as failed and exit (no claim/execute).",
        )

    def handle(self, *args, **options):
        once = bool(options["once"])
        recover_only = bool(options["recover_stale_only"])
        if once and recover_only:
            raise CommandError("Use either --once or --recover-stale-only, not both.")

        try:
            worker_settings = load_worker_settings()
            worker_settings.validate()
        except WorkerConfigError as exc:
            raise CommandError(str(exc)) from exc

        daemon = not once and not recover_only
        if daemon and connection.vendor != "postgresql":
            raise CommandError(
                "run_db_job_worker daemon requires PostgreSQL (advisory lock). "
                "Use --once or --recover-stale-only, or set DATABASE_URL."
            )

        runtime = WorkerRuntime()

        def _handle_signal(signum, _frame):
            self.stdout.write(f"Received signal {signum}; stopping after current job.")
            runtime.stop_event.set()

        previous_int = signal.getsignal(signal.SIGINT)
        previous_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        def on_cycle(result):
            if result.claimed:
                outcome = "succeeded" if result.succeeded else "failed"
                self.stdout.write(
                    f"Claimed {result.job_type} job {result.job_id}: {outcome}"
                )
            elif result.recovered:
                self.stdout.write(f"Recovered {result.recovered} stale job(s).")

        try:
            result = run_worker_loop(
                once=once,
                recover_stale_only=recover_only,
                worker_settings=worker_settings,
                runtime=runtime,
                on_cycle=on_cycle,
            )
        except WorkerLockError as exc:
            raise CommandError(str(exc)) from exc
        finally:
            signal.signal(signal.SIGINT, previous_int)
            signal.signal(signal.SIGTERM, previous_term)

        if recover_only:
            self.stdout.write(
                self.style.NOTICE(f"Recovered {result.recovered} stale job(s).")
            )
            return

        if result.claimed == 0 and not recover_only:
            self.stdout.write("No queued jobs found.")

        self.stdout.write(
            self.style.NOTICE(
                "Summary: "
                f"claimed={result.claimed} succeeded={result.succeeded} "
                f"failed={result.failed} recovered={result.recovered}"
            )
        )
