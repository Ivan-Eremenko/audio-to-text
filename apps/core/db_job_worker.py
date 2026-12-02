"""Unified PostgreSQL consumer for ASR, NER, EntitySummary, embedding, and meeting-context DB jobs.

Reuses existing per-type claim/execute helpers. See ADR-012.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Protocol

from django.conf import settings
from django.db import close_old_connections, connection, connections, transaction
from django.utils import timezone

from apps.analysis.meeting_context_job_runner import (
    claim_queued_job as claim_meeting_context_job,
    execute_claimed_meeting_context_job,
    fail_meeting_context_job,
)
from apps.analysis.entity_summary_job_runner import (
    claim_queued_job as claim_entity_summary_job,
    execute_claimed_entity_summary_job,
    fail_entity_summary_job,
)
from apps.analysis.entity_embedding_job_runner import (
    claim_queued_job as claim_entity_embedding_job,
    execute_claimed_entity_embedding_job,
    fail_entity_embedding_job,
)
from apps.analysis.models import (
    EntityEmbeddingRunJob,
    EntitySummaryRunJob,
    MeetingSummaryRunJob,
    NerRunJob,
)
from apps.analysis.ner_job_runner import (
    claim_queued_job as claim_ner_job,
    execute_claimed_ner_job,
    fail_ner_job,
)
from apps.analysis.services import finish_ner_run
from apps.meetings.asr_job_runner import (
    claim_queued_job as claim_asr_job,
    execute_claimed_asr_job,
    fail_asr_job,
)
from apps.meetings.models import AsrRunJob

logger = logging.getLogger(__name__)


def _close_old_connections_if_idle() -> None:
    """Close stale DB connections between daemon cycles.

    Skip while Django is inside an atomic block (pytest-django wraps tests
    that way). Closing there drops the test connection.
    """
    if connection.in_atomic_block:
        return
    close_old_connections()

STALE_WORKER_JOB = "STALE_WORKER_JOB"
JOB_ASR = "asr"
JOB_NER = "ner"
JOB_ENTITY_SUMMARY = "entity_summary"
JOB_ENTITY_EMBEDDING = "entity_embedding"
JOB_MEETING_CONTEXT = "meeting_context"


class WorkerLockError(RuntimeError):
    """Raised when this process cannot become the singleton consumer."""


class WorkerConfigError(ValueError):
    """Raised when worker settings are invalid."""


class WorkerLock(Protocol):
    def acquire(self) -> bool: ...

    def release(self) -> None: ...


class NullLock:
    """Always-acquired lock for SQLite / unit tests."""

    def acquire(self) -> bool:
        return True

    def release(self) -> None:
        return None


class PostgresAdvisoryLock:
    """Session-level ``pg_try_advisory_lock`` held on a dedicated connection."""

    def __init__(self, key: int, key2: int | None = None):
        self.key = int(key)
        self.key2 = None if key2 is None else int(key2)
        self._connection = None

    def acquire(self) -> bool:
        conn = connections.create_connection("default")
        conn.ensure_connection()
        if conn.vendor != "postgresql":
            conn.close()
            return True
        with conn.cursor() as cursor:
            if self.key2 is None:
                cursor.execute("SELECT pg_try_advisory_lock(%s)", [self.key])
            else:
                cursor.execute(
                    "SELECT pg_try_advisory_lock(%s, %s)", [self.key, self.key2]
                )
            acquired = bool(cursor.fetchone()[0])
        if not acquired:
            conn.close()
            return False
        self._connection = conn
        return True

    def release(self) -> None:
        conn = self._connection
        self._connection = None
        if conn is None:
            return
        try:
            if conn.vendor == "postgresql":
                with conn.cursor() as cursor:
                    if self.key2 is None:
                        cursor.execute("SELECT pg_advisory_unlock(%s)", [self.key])
                    else:
                        cursor.execute(
                            "SELECT pg_advisory_unlock(%s, %s)", [self.key, self.key2]
                        )
        except Exception:  # noqa: BLE001 - best-effort unlock
            logger.exception("Failed to release PostgreSQL advisory lock")
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - closing is best-effort
                logger.exception("Failed to close advisory-lock connection")


@dataclass(frozen=True)
class WorkerSettings:
    idle_interval_sec: float
    max_idle_interval_sec: float
    idle_backoff_multiplier: float
    stale_asr_timeout_sec: int
    stale_ner_timeout_sec: int
    stale_entity_summary_timeout_sec: int
    stale_entity_embedding_timeout_sec: int
    stale_meeting_context_timeout_sec: int
    advisory_lock_key: int

    @property
    def stale_timeouts(self) -> dict[str, timedelta]:
        return {
            JOB_ASR: timedelta(seconds=self.stale_asr_timeout_sec),
            JOB_NER: timedelta(seconds=self.stale_ner_timeout_sec),
            JOB_ENTITY_SUMMARY: timedelta(
                seconds=self.stale_entity_summary_timeout_sec
            ),
            JOB_ENTITY_EMBEDDING: timedelta(
                seconds=self.stale_entity_embedding_timeout_sec
            ),
            JOB_MEETING_CONTEXT: timedelta(
                seconds=self.stale_meeting_context_timeout_sec
            ),
        }

    def validate(self) -> None:
        if self.idle_interval_sec <= 0:
            raise WorkerConfigError("DB_JOB_WORKER_IDLE_INTERVAL_SEC must be > 0")
        if self.max_idle_interval_sec < self.idle_interval_sec:
            raise WorkerConfigError(
                "DB_JOB_WORKER_MAX_IDLE_INTERVAL_SEC must be >= idle interval"
            )
        if self.idle_backoff_multiplier < 1:
            raise WorkerConfigError(
                "DB_JOB_WORKER_IDLE_BACKOFF_MULTIPLIER must be >= 1"
            )
        for label, value in (
            ("ASR", self.stale_asr_timeout_sec),
            ("NER", self.stale_ner_timeout_sec),
            ("EntitySummary", self.stale_entity_summary_timeout_sec),
            ("EntityEmbedding", self.stale_entity_embedding_timeout_sec),
            ("MeetingContext", self.stale_meeting_context_timeout_sec),
        ):
            if value <= 0:
                raise WorkerConfigError(f"stale timeout for {label} must be > 0")
        if self.advisory_lock_key == 0:
            raise WorkerConfigError(
                "DB_JOB_WORKER_ADVISORY_LOCK_KEY must be a non-zero integer"
            )


@dataclass
class WorkerRuntime:
    now: Callable[[], datetime] = field(default=timezone.now)
    close_old_connections: Callable[[], None] = field(
        default=_close_old_connections_if_idle
    )
    stop_event: threading.Event = field(default_factory=threading.Event)
    wait: Callable[[float], bool] | None = None

    def __post_init__(self) -> None:
        if self.wait is None:
            self.wait = self.stop_event.wait

    def stop_requested(self) -> bool:
        return self.stop_event.is_set()


@dataclass(frozen=True)
class SelectedJob:
    key: str
    job: Any


@dataclass(frozen=True)
class WorkerCycleResult:
    recovered: int = 0
    claimed: bool = False
    job_type: str | None = None
    job_id: str | None = None
    succeeded: bool | None = None
    raced: bool = False


@dataclass(frozen=True)
class WorkerRunResult:
    cycles: int
    recovered: int
    claimed: int
    succeeded: int
    failed: int


@dataclass(frozen=True)
class _JobAdapter:
    key: str
    model: Any
    claim: Callable
    execute: Callable
    fail_exception: Callable
    fail_stale: Callable
    select_related: tuple[str, ...] = ()


def load_worker_settings() -> WorkerSettings:
    return WorkerSettings(
        idle_interval_sec=float(settings.DB_JOB_WORKER_IDLE_INTERVAL_SEC),
        max_idle_interval_sec=float(settings.DB_JOB_WORKER_MAX_IDLE_INTERVAL_SEC),
        idle_backoff_multiplier=float(
            settings.DB_JOB_WORKER_IDLE_BACKOFF_MULTIPLIER
        ),
        stale_asr_timeout_sec=int(settings.DB_JOB_WORKER_STALE_ASR_TIMEOUT_SEC),
        stale_ner_timeout_sec=int(settings.DB_JOB_WORKER_STALE_NER_TIMEOUT_SEC),
        stale_entity_summary_timeout_sec=int(
            settings.DB_JOB_WORKER_STALE_ENTITY_SUMMARY_TIMEOUT_SEC
        ),
        stale_entity_embedding_timeout_sec=int(
            settings.DB_JOB_WORKER_STALE_ENTITY_EMBEDDING_TIMEOUT_SEC
        ),
        stale_meeting_context_timeout_sec=int(
            settings.DB_JOB_WORKER_STALE_MEETING_CONTEXT_TIMEOUT_SEC
        ),
        advisory_lock_key=int(settings.DB_JOB_WORKER_ADVISORY_LOCK_KEY),
    )


def default_worker_lock(worker_settings: WorkerSettings) -> WorkerLock:
    if connection.vendor == "postgresql":
        return PostgresAdvisoryLock(worker_settings.advisory_lock_key)
    return NullLock()


def _stale_recovery_metadata(job, *, job_type: str, now: datetime) -> dict:
    started = job.started_at.isoformat() if job.started_at else None
    created = job.created_at.isoformat() if job.created_at else None
    return {
        "recovery_code": STALE_WORKER_JOB,
        "job_type": job_type,
        "recovered_at": now.isoformat(),
        "started_at": started,
        "created_at": created,
        "stage": "stale_recovery",
    }


def _fail_stale_asr(job: AsrRunJob, *, now: datetime) -> AsrRunJob:
    meta = _stale_recovery_metadata(job, job_type=JOB_ASR, now=now)
    job.mark_failed(
        STALE_WORKER_JOB,
        message="Worker left this ASR job running.",
        metadata=meta,
    )
    job.refresh_from_db()
    return job


def _fail_stale_ner(job: NerRunJob, *, now: datetime) -> NerRunJob:
    meta = _stale_recovery_metadata(job, job_type=JOB_NER, now=now)
    job.mark_failed(
        STALE_WORKER_JOB,
        message="Worker left this NER job running.",
        metadata=meta,
    )
    finish_ner_run(
        job.meeting,
        success=False,
        exc_or_code=STALE_WORKER_JOB,
        message="Worker left this NER job running.",
        metadata=meta,
    )
    job.refresh_from_db()
    return job


def _fail_stale_entity_summary(
    job: EntitySummaryRunJob, *, now: datetime
) -> EntitySummaryRunJob:
    meta = _stale_recovery_metadata(job, job_type=JOB_ENTITY_SUMMARY, now=now)
    job.mark_failed(
        STALE_WORKER_JOB,
        message="Worker left this entity summary job running.",
        metadata=meta,
    )
    job.refresh_from_db()
    return job


def _fail_stale_entity_embedding(
    job: EntityEmbeddingRunJob, *, now: datetime
) -> EntityEmbeddingRunJob:
    meta = _stale_recovery_metadata(job, job_type=JOB_ENTITY_EMBEDDING, now=now)
    job.mark_failed(
        STALE_WORKER_JOB,
        message="Worker left this entity embedding job running.",
        metadata=meta,
    )
    job.refresh_from_db()
    return job


def _fail_stale_meeting_context(
    job: MeetingSummaryRunJob, *, now: datetime
) -> MeetingSummaryRunJob:
    meta = _stale_recovery_metadata(job, job_type=JOB_MEETING_CONTEXT, now=now)
    job.mark_failed(
        STALE_WORKER_JOB,
        message="Worker left this meeting context job running.",
        metadata=meta,
    )
    job.refresh_from_db()
    return job


JOB_ADAPTERS: tuple[_JobAdapter, ...] = (
    _JobAdapter(
        key=JOB_ASR,
        model=AsrRunJob,
        claim=lambda job: claim_asr_job(job),
        execute=lambda job: execute_claimed_asr_job(job),
        fail_exception=lambda job, exc: fail_asr_job(job, exc),
        fail_stale=_fail_stale_asr,
        select_related=("meeting",),
    ),
    _JobAdapter(
        key=JOB_NER,
        model=NerRunJob,
        claim=lambda job: claim_ner_job(job),
        execute=lambda job: execute_claimed_ner_job(job),
        fail_exception=lambda job, exc: fail_ner_job(job, exc),
        fail_stale=_fail_stale_ner,
        select_related=("meeting",),
    ),
    _JobAdapter(
        key=JOB_ENTITY_SUMMARY,
        model=EntitySummaryRunJob,
        claim=lambda job: claim_entity_summary_job(job),
        execute=lambda job: execute_claimed_entity_summary_job(job),
        fail_exception=lambda job, exc: fail_entity_summary_job(job, exc),
        fail_stale=_fail_stale_entity_summary,
        select_related=("meeting",),
    ),
    _JobAdapter(
        key=JOB_ENTITY_EMBEDDING,
        model=EntityEmbeddingRunJob,
        claim=lambda job: claim_entity_embedding_job(job),
        execute=lambda job: execute_claimed_entity_embedding_job(job),
        fail_exception=lambda job, exc: fail_entity_embedding_job(job, exc),
        fail_stale=_fail_stale_entity_embedding,
        select_related=("project",),
    ),
    _JobAdapter(
        key=JOB_MEETING_CONTEXT,
        model=MeetingSummaryRunJob,
        claim=lambda job: claim_meeting_context_job(job),
        execute=lambda job: execute_claimed_meeting_context_job(job),
        fail_exception=lambda job, exc: fail_meeting_context_job(job, exc),
        fail_stale=_fail_stale_meeting_context,
        select_related=("meeting",),
    ),
)


def _adapter_map() -> dict[str, _JobAdapter]:
    return {adapter.key: adapter for adapter in JOB_ADAPTERS}


def peek_oldest_queued(model):
    return (
        model.objects.filter(status=model.Status.QUEUED)
        .order_by("created_at", "id")
        .only("id", "created_at")
        .first()
    )


def select_global_fifo_job() -> SelectedJob | None:
    """Peek the oldest queued row across ASR, NER, EntitySummary, embeddings, and meeting context."""
    candidates: list[tuple[datetime, Any, _JobAdapter, Any]] = []
    for adapter in JOB_ADAPTERS:
        job = peek_oldest_queued(adapter.model)
        if job is None:
            continue
        candidates.append((job.created_at, job.id, adapter, job))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    _created_at, _job_id, adapter, job = candidates[0]
    return SelectedJob(key=adapter.key, job=job)


def claim_selected_job(selected: SelectedJob):
    adapter = _adapter_map()[selected.key]
    return adapter.claim(selected.job)


def recover_stale_jobs(
    *,
    now: datetime | None = None,
    worker_settings: WorkerSettings | None = None,
    skip_job_ids: set | None = None,
) -> list[Any]:
    """Fail running jobs older than the per-type timeout. Does not requeue."""
    now = now or timezone.now()
    worker_settings = worker_settings or load_worker_settings()
    skip_job_ids = skip_job_ids or set()
    recovered: list[Any] = []
    timeouts = worker_settings.stale_timeouts

    for adapter in JOB_ADAPTERS:
        cutoff = now - timeouts[adapter.key]
        with transaction.atomic():
            qs = adapter.model.objects.select_for_update(of=("self",)).filter(
                status=adapter.model.Status.RUNNING
            )
            if adapter.select_related:
                qs = qs.select_related(*adapter.select_related)
            if skip_job_ids:
                qs = qs.exclude(pk__in=skip_job_ids)
            for job in qs:
                started = job.started_at or job.created_at
                if started is None or started > cutoff:
                    continue
                adapter.fail_stale(job, now=now)
                recovered.append(job)
                logger.warning(
                    "Recovered stale %s job %s as %s",
                    adapter.key,
                    job.pk,
                    STALE_WORKER_JOB,
                )
    return recovered


def _next_idle_interval(current: float, worker_settings: WorkerSettings) -> float:
    nxt = current * worker_settings.idle_backoff_multiplier
    return min(nxt, worker_settings.max_idle_interval_sec)


def run_one_cycle(
    *,
    worker_settings: WorkerSettings,
    runtime: WorkerRuntime,
    skip_job_ids: set | None = None,
) -> WorkerCycleResult:
    """Recover stale jobs, then claim and execute at most one global-FIFO job."""
    recovered = recover_stale_jobs(
        now=runtime.now(),
        worker_settings=worker_settings,
        skip_job_ids=skip_job_ids,
    )
    selected = select_global_fifo_job()
    if selected is None:
        return WorkerCycleResult(recovered=len(recovered))

    claimed = claim_selected_job(selected)
    if claimed is None:
        return WorkerCycleResult(recovered=len(recovered), raced=True)

    adapter = _adapter_map()[selected.key]
    succeeded: bool | None = None
    try:
        ok, claimed = adapter.execute(claimed)
        succeeded = bool(ok)
    except Exception as exc:  # noqa: BLE001 - isolate executor crashes
        logger.exception(
            "Executor crashed for %s job %s", selected.key, claimed.pk
        )
        try:
            claimed = adapter.fail_exception(claimed, exc)
        except Exception:  # noqa: BLE001 - still keep the loop alive
            logger.exception(
                "Failed to mark crashed %s job %s as failed",
                selected.key,
                claimed.pk,
            )
        succeeded = False

    return WorkerCycleResult(
        recovered=len(recovered),
        claimed=True,
        job_type=selected.key,
        job_id=str(claimed.pk),
        succeeded=succeeded,
    )


def run_worker_loop(
    *,
    once: bool = False,
    recover_stale_only: bool = False,
    worker_settings: WorkerSettings | None = None,
    runtime: WorkerRuntime | None = None,
    lock: WorkerLock | None = None,
    acquire_lock: bool = True,
    on_cycle: Callable[[WorkerCycleResult], None] | None = None,
) -> WorkerRunResult:
    """Run the consumer loop. Holds the advisory lock for the whole run."""
    worker_settings = worker_settings or load_worker_settings()
    worker_settings.validate()
    runtime = runtime or WorkerRuntime()
    lock = lock if lock is not None else default_worker_lock(worker_settings)

    if acquire_lock and not lock.acquire():
        raise WorkerLockError(
            "Another run_db_job_worker is already running "
            "(PostgreSQL advisory lock is held)."
        )

    cycles = 0
    recovered_total = 0
    claimed_total = 0
    succeeded_total = 0
    failed_total = 0
    idle = worker_settings.idle_interval_sec

    try:
        if recover_stale_only:
            recovered = recover_stale_jobs(
                now=runtime.now(),
                worker_settings=worker_settings,
            )
            return WorkerRunResult(
                cycles=0,
                recovered=len(recovered),
                claimed=0,
                succeeded=0,
                failed=0,
            )

        while not runtime.stop_requested():
            runtime.close_old_connections()
            result = run_one_cycle(
                worker_settings=worker_settings,
                runtime=runtime,
            )
            cycles += 1
            recovered_total += result.recovered
            if on_cycle is not None:
                on_cycle(result)

            if result.claimed:
                claimed_total += 1
                if result.succeeded:
                    succeeded_total += 1
                else:
                    failed_total += 1
                idle = worker_settings.idle_interval_sec
                if once:
                    break
                continue

            if result.raced:
                # Lost the peeked job; immediately re-select the new oldest.
                if once:
                    continue
                continue

            if once:
                break
            if runtime.wait(idle):
                break
            idle = _next_idle_interval(idle, worker_settings)
    finally:
        if acquire_lock:
            lock.release()

    return WorkerRunResult(
        cycles=cycles,
        recovered=recovered_total,
        claimed=claimed_total,
        succeeded=succeeded_total,
        failed=failed_total,
    )
