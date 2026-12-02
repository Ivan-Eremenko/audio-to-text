# Meeting context generation (MeetingSummary)

Production **meeting context** stored on `MeetingSummary`. This is a
whole-meeting summary. Per-entity positions stay on `EntitySummary`.

Coverage counts on the meeting page are informational. There is no topic-gate
enforcement in this tree. A row counts as eligible when it is a non-stub,
current, embedded summary whose transcript hash still matches.

## Prerequisites

- oMLX running with an OpenAI-compatible API
  (`LLM_BASE_URL`, default `http://127.0.0.1:8001/v1`); LM Studio
  (`LM_STUDIO_BASE_URL`, default `http://127.0.0.1:1234/v1`) is the automatic fallback
- At least one model in READY/loaded state, **or** set `MEETING_CONTEXT_MODEL`
  (falls back to `ENTITY_SUMMARY_MODEL`, then the first READY model)
- Chronological `SpeakerTurn` rows for the meeting
- Topic embeddings require PostgreSQL + pgvector (SQLite is fail-closed after
  a successful apply: the summary row stays, the job fails at `stage=embed`)

## What is generated

One current `MeetingSummary` row per meeting:

- `summary_text` (2–4 sentences), `purpose`, `workstreams`,
  `decisions_or_outcomes`, `central_domain_terms`, `incidental_terms`
- transcript / context hashes, prompt/pipeline/model provenance
- topic embedding of `purpose + workstreams + outcomes` only
  (`pipeline_version=meeting-context-embedding-v1`)
- `prompt_version=meeting-context-prompt-v3`: narrative fields (`summary_text`,
  `purpose`, workstreams, outcomes) stay in the transcript language; reduce
  cites `source_chunk_ids` (`c0`, `c3`); turn UUIDs are attached from map
  chunks after JSON parse. Overlong incidental/central terms (>120 chars)
  are dropped instead of failing the meeting.

An incidental tool (Excel as an export file) is **not** a workstream unless
the transcript has an evidence-backed stream of work about that tool.

Legacy stub `generate_summaries_for_meeting()` (`model_name=deterministic-w4-mvp`)
is not gate-eligible and must not delete or overwrite an LLM row.

## CLI (sync)

Dry-run (export → map/reduce LLM → validate, no DB writes):

```bash
python manage.py generate_meeting_contexts --meeting <uuid> --dry-run
```

Apply (upsert the single MeetingSummary row and encode the topic vector):

```bash
python manage.py generate_meeting_contexts --meeting <uuid> --apply
```

`--model <id>` overrides the local LLM. Do not pass `--apply` and `--dry-run`
together. Empty transcripts fail without writing a row.

## Jobs (async)

`MeetingSummaryRunJob` is meeting-scoped. One active `queued`/`running` row
per meeting. Stages in `metadata`: `export | map | reduce | validate | apply | embed`.

Auto-enqueue (`MEETING_CONTEXT_AUTO_ENQUEUE`, default true) after:

- successful ASR that created speaker turns
- transcript import that created speaker turns (`transaction.on_commit`)

Kill-switch: `MEETING_CONTEXT_DISABLED_PROJECT_IDS`. Reuses an active job.
Editors can also queue, retry, or refresh from the meeting page
(`#meeting-context-ctrl`); see below.

Keep `run_db_job_worker` running (full ML env, local LLM reachable). Operator
fallback after stopping the daemon:

```bash
python manage.py run_meeting_context_jobs --once
python manage.py run_meeting_context_jobs --once --limit 3
python manage.py backfill_meeting_contexts --dry-run
python manage.py backfill_meeting_contexts --project <uuid>
python manage.py reembed_meeting_contexts --project <uuid> --dry-run
python manage.py reembed_meeting_contexts --project <uuid>
```

`reembed_meeting_contexts` retries topic vectors for stored LLM
`MeetingSummary` rows. It does **not** call the meeting-context LLM. Matching
hash + cohort rows are skipped (idempotent). `--encoder fake` is for tests.
Stub `deterministic-w4-mvp` rows are excluded.

See [background_job_worker.md](background_job_worker.md).

Hash-skip: if transcript hash, pipeline version, and requested `model_id`
match the current LLM row, the job only retries embedding. A different
selected model forces a full map/reduce. Embed failure leaves the summary
(not gate-eligible) and fails the job at `stage=embed`.

## Independence

- Input is chronological `SpeakerTurn`. NER / EntitySummary is not required.
- The EntitySummary pipeline does **not** create or overwrite `MeetingSummary`.
- Contradiction jobs snapshot `meeting_context_coverage` in job metadata and
  **do not** call the meeting-context LLM. Incomplete coverage does not block
  retrieval/verifier (fail-open).

## Eligibility

A row is eligible for coverage counts when all of the following hold:

- `pipeline_version=meeting-context-v1`
- `model_name` is not `deterministic-w4-mvp`
- `is_stale=false`
- transcript hash matches current turns
- context hash matches current purpose/workstreams/outcomes
- the meeting-context embedding is present and current

The informational floor is `DEFAULT_CONTEXT_ELIGIBLE_MIN_RATIO` (0.80) in
`src/contracts/meeting_context.py`.

```bash
python manage.py backfill_meeting_contexts --project <uuid>
python manage.py reembed_meeting_contexts --project <uuid>
```

`gate_enabled` in that JSON follows production `topic_gate.mode != shadow`.
Until YAML `mode` changes, it stays `false`.

### Incidental Excel-like smoke (operator)

Pick two meetings that mention a tool (Excel, Sheets) only as an export file.
Confirm `purpose` / `workstreams` differ and the tool is **not** a workstream
unless the transcript has an evidence-backed stream of work about that tool.
This is a checklist, not a new LLM path.

Stop embedding backfill if mixed topic cohorts appear or if diagnose JSON
contains purpose/workstream text.

Admin: pipeline/hash/stale/`embedded_at` plus a short `summary_text`.

## Meeting page (manual start)

The meeting detail header places **Meeting context** (`#meeting-context-ctrl`)
beside NER in `.meet-hdr-ctrls`. Editors with `can_edit_meeting` can queue a `MeetingSummaryRunJob`
without waiting for auto-enqueue:

- **Generate context** — no current LLM row (or stub-only)
- **Refresh context** — stale, unembedded, or already gate-eligible
- **Retry** — last job failed

The POST only enqueues; the LLM runs in `run_db_job_worker` /
`run_meeting_context_jobs`. Select a READY local LLM model (same priority as
the worker: `MEETING_CONTEXT_MODEL` → `ENTITY_SUMMARY_MODEL` → first READY).
An empty transcript, project kill-switch, or missing READY catalog disables
start. An active queued/running job is reused; the current eligible context
stays readable until a successful atomic replace. When an LLM summary exists,
**View summary** opens the stored overview (purpose, workstreams, terms)
without provenance UUIDs; **Download JSON** saves the same fields as an
attachment. Viewers can read or download; editors can also refresh or delete.
Delete removes the `MeetingSummary` row. Stub `deterministic-w4-mvp` rows
do not get a view/download/delete control.

HTMX polls `/analysis/meetings/<id>/meeting-context/status/` every 3s and
shows stage (`export` / `map` / `reduce` / `validate` / `apply` / `embed`)
plus chunk progress and a short description of each step. The header chip
tracks the job row: **Queued** until a worker claims it, then **Running**.
A terminal status triggers a page refresh. The summary popup is
`/analysis/meetings/<id>/meeting-context/`. JSON download is
`/analysis/meetings/<id>/meeting-context/export.json`. Delete is
`POST /analysis/meetings/<id>/meeting-context/delete/`.

Auto-enqueue after ASR/import is unchanged. The button is the visible retry
and refresh path.
