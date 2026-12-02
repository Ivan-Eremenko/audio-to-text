# Background DB-job worker

Supervised consumer for `AsrRunJob`, `NerRunJob`, `EntitySummaryRunJob`,
`EntityEmbeddingRunJob`, and `MeetingSummaryRunJob`.
PostgreSQL job tables are the only status source. There is no REST API, broker,
Celery, RQ, or Huey.

## Local processes

Run three processes against the same PostgreSQL database:

1. PostgreSQL 16 (`docker compose up -d --wait db`).
2. Django web (`python manage.py runserver`).
3. Worker (`python manage.py run_db_job_worker`) in a **second terminal**.

The worker must use the **full ML environment** (`requirements.txt`), not
`requirements-web.txt` alone. ASR calls `AudioTranscriber`; NER, EntitySummary,
and meeting context call the local LLM (oMLX,
with LM Studio as fallback); embeddings call
local `sentence-transformers`. A web-only venv will fail those jobs with a
sanitized error instead of leaving them `running`.

Confirmed **Run ASR** / **Run live NER** / **Summarize** only creates a
`queued` row. The worker claims it. The browser polls HTMX status partials
every 3s while the job is `queued` or `running`.

Do **not** add web/worker images to `compose.yaml` in this wave.

### Local LLM (oMLX / LM Studio)

For live NER and EntitySummary, oMLX should be reachable on
`http://127.0.0.1:8001/v1` (or `LLM_BASE_URL`) with a loaded model. oMLX
requires a Bearer token: set `LLM_API_KEY` to the key from oMLX Security, or
leave it unset to read `~/.omlx/settings.json`. If oMLX is down or reports no
models, the provider falls back to LM Studio on
`http://127.0.0.1:1234/v1` (or `LM_STUDIO_BASE_URL`). Quick check:

```bash
curl -s http://127.0.0.1:8001/v1/models \
  -H "Authorization: Bearer ${LLM_API_KEY:?set LLM_API_KEY or use the oMLX Security key}" \
  | python3 -c "import sys,json; d=json.load(sys.stdin); print('\n'.join(m['id'] for m in d.get('data',[])))"
```

ASR does not need the local LLM.

The EXO Thunderbolt cluster (`http://127.0.0.1:52415`) is a separate local
runtime and is **not** wired into this worker. Setup:
[exo_thunderbolt_cluster.md](exo_thunderbolt_cluster.md).

## Commands

```bash
# Daemon (default). Requires PostgreSQL.
python manage.py run_db_job_worker

# Smoke: recover stale, claim at most one job, exit.
python manage.py run_db_job_worker --once

# Ops: fail stale running jobs, do not claim.
python manage.py run_db_job_worker --recover-stale-only
```

`--once` and `--recover-stale-only` are mutually exclusive. `--once` /
`--recover-stale-only` work on SQLite (no advisory lock). The daemon refuses
non-PostgreSQL.

Typed one-shot fallbacks (stop the daemon first so two consumers do not
compete):

```bash
python manage.py run_asr_jobs --once
python manage.py run_ner_jobs --once --limit 3
python manage.py run_entity_summary_jobs --once
python manage.py run_entity_embedding_jobs --once
python manage.py run_meeting_context_jobs --once
```

`compose.yaml` is not extended for the worker. Do not embed
`prune_superseded_ner_history` in the worker loop.

## Signals and shutdown

SIGINT / SIGTERM set a stop flag. The **current executor is not killed**.
The loop exits **before the next claim**. `TimeoutStopSec` / `stopwaitsecs`
must be at least as long as the slowest job (ASR stale timeout default is
7200s).

## Advisory lock

The daemon holds `pg_try_advisory_lock` on a dedicated connection (key
`DB_JOB_WORKER_ADVISORY_LOCK_KEY`, default `8120012`) so
`close_old_connections()` does not drop the lock.

A second daemon exits:

```text
Another run_db_job_worker is already running (PostgreSQL advisory lock is held).
```

The lock is released on normal exit or when the lock connection drops. Partial
unique constraints remain the per-meeting safety net.

## Empty queue backoff

When the queue is empty the worker sleeps `DB_JOB_WORKER_IDLE_INTERVAL_SEC`
(default 2s), then multiplies by `DB_JOB_WORKER_IDLE_BACKOFF_MULTIPLIER`
(default 2) up to `DB_JOB_WORKER_MAX_IDLE_INTERVAL_SEC` (default 30s). After
real work the interval resets to the minimum.

## Stale recovery (fail-only)

Jobs left `running` after a crash are **not** retried. After the per-type
timeout the worker marks them `failed` with code `STALE_WORKER_JOB` and
recovery metadata (`recovery_code`, `job_type`, `recovered_at`, timestamps).
Defaults: ASR 7200s, NER 3600s, EntitySummary 3600s, EntityEmbedding 3600s,
MeetingContext 3600s (`DB_JOB_WORKER_STALE_MEETING_CONTEXT_TIMEOUT_SEC`).

For NER it also moves `MeetingAnalysisState` from `running` to `error` via
`finish_ner_run`. A new run requires a confirmed Retry/Rerun Start POST.

```bash
python manage.py run_db_job_worker --recover-stale-only
```

## Diagnose queued / running / failed

```bash
docker compose exec db psql -U audiototext -d audiototext -c "
SELECT 'asr' AS kind, id, status, created_at, started_at, completed_at, error_code
FROM meetings_asrrunjob
UNION ALL
SELECT 'ner', id, status, created_at, started_at, completed_at, error_code
FROM analysis_nerrunjob
UNION ALL
SELECT 'entity_summary', id, status, created_at, started_at, completed_at, error_code
FROM analysis_entitysummaryrunjob
UNION ALL
SELECT 'entity_embedding', id, status, created_at, started_at, completed_at, error_code
FROM entity_embedding_run_jobs
UNION ALL
SELECT 'meeting_context', id, status, created_at, started_at, completed_at, error_code
FROM meeting_summary_run_jobs
ORDER BY created_at;"
```

Look for `error_code = STALE_WORKER_JOB` after a crash. Fresh `running` rows
younger than the timeout are left alone.

## Crash rehearsal

1. Queue a job from the UI and confirm HTMX shows `queued` then `running`.
2. Kill the worker with `kill -9` while a job is `running` (or stop it and
   leave a `running` row with an old `started_at` for a controlled test).
3. Restart the worker, or run `--recover-stale-only` after the timeout (tests
   use a short timeout; production waits hours).
4. Confirm the job is `failed` with `STALE_WORKER_JOB`. For NER, meeting
   `ner_status` is `error`.
5. Confirm Retry / Rerun from the UI creates a **new** queued job. Recovery
   itself does not requeue.

SIGTERM during a fake/controlled job should finish that job, then exit
without claiming the next one.

## Settings

From `.env` (see `.env.example`):

| Variable | Default | Meaning |
| --- | --- | --- |
| `DB_JOB_WORKER_IDLE_INTERVAL_SEC` | 2 | Minimum empty-queue sleep |
| `DB_JOB_WORKER_MAX_IDLE_INTERVAL_SEC` | 30 | Cap on exponential wait |
| `DB_JOB_WORKER_IDLE_BACKOFF_MULTIPLIER` | 2 | Wait multiplier when idle |
| `DB_JOB_WORKER_STALE_ASR_TIMEOUT_SEC` | 7200 | Fail ASR `running` after this |
| `DB_JOB_WORKER_STALE_NER_TIMEOUT_SEC` | 3600 | Fail NER `running` after this |
| `DB_JOB_WORKER_STALE_ENTITY_SUMMARY_TIMEOUT_SEC` | 3600 | Fail EntitySummary `running` after this |
| `DB_JOB_WORKER_STALE_ENTITY_EMBEDDING_TIMEOUT_SEC` | 3600 | Fail EntityEmbedding `running` after this |
| `DB_JOB_WORKER_STALE_CONTRADICTION_TIMEOUT_SEC` | 3600 | Fail Contradiction `running` after this |
| `DB_JOB_WORKER_STALE_MEETING_CONTEXT_TIMEOUT_SEC` | 3600 | Fail MeetingContext `running` after this |
| `DB_JOB_WORKER_ADVISORY_LOCK_KEY` | 8120012 | Non-zero PostgreSQL advisory lock key |

The management command rejects non-positive intervals/timeouts and a zero lock
key.

## Supervisor examples

Restart the process if it exits. Send SIGTERM on stop. Give the current job
time to finish.

### systemd

```ini
[Unit]
Description=AudioToText DB job worker
After=network.target postgresql.service

[Service]
Type=simple
WorkingDirectory=/path/to/AudioToText
EnvironmentFile=/path/to/AudioToText/.env
ExecStart=/path/to/venv/bin/python manage.py run_db_job_worker
Restart=always
RestartSec=5
KillSignal=SIGTERM
TimeoutStopSec=7200

[Install]
WantedBy=multi-user.target
```

### supervisord

```ini
[program:audiototext-db-job-worker]
command=/path/to/venv/bin/python manage.py run_db_job_worker
directory=/path/to/AudioToText
autostart=true
autorestart=true
stopsignal=TERM
stopwaitsecs=7200
```

### launchd (macOS)

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.audiototext.db-job-worker</string>
  <key>WorkingDirectory</key>
  <string>/path/to/AudioToText</string>
  <key>ProgramArguments</key>
  <array>
    <string>/path/to/venv/bin/python</string>
    <string>manage.py</string>
    <string>run_db_job_worker</string>
  </array>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>5</integer>
</dict>
</plist>
```

## Daily prune (separate timer)

Do **not** run `prune_superseded_ner_history` inside `run_db_job_worker`.
Schedule it as its own cron / systemd timer / launchd StartCalendarInterval.

```bash
# Daily dry-run first, then drop --dry-run.
python manage.py prune_superseded_ner_history --dry-run
python manage.py prune_superseded_ner_history
```

Example crontab (03:00 local):

```cron
0 3 * * * cd /path/to/AudioToText && /path/to/venv/bin/python manage.py prune_superseded_ner_history
```

Example systemd timer:

```ini
# /etc/systemd/system/audiototext-prune-ner.service
[Service]
Type=oneshot
WorkingDirectory=/path/to/AudioToText
EnvironmentFile=/path/to/AudioToText/.env
ExecStart=/path/to/venv/bin/python manage.py prune_superseded_ner_history

# /etc/systemd/system/audiototext-prune-ner.timer
[Timer]
OnCalendar=daily
Persistent=true
[Install]
WantedBy=timers.target
```

The Review Queue
**Prune NER history** button remains an operator safety net.
