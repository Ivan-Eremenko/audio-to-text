# ML State Contract (MVP Bridge)

## Status

Accepted for Day 6–7 bridge work. The CLI-driven bridge is complete and remains
the foundation for web ML milestones in [web_ml_mvp_roadmap.md](../roadmap/web_ml_mvp_roadmap.md).

This document is still the source of truth for `MeetingAnalysisState` lifecycle
and readiness. Web-triggered import / Run NER must **extend this contract, not
fork it**: the same status transitions and service helpers apply whether the
caller is a management command or a Django view.

**Web ASR** does **not** add statuses to `MeetingAnalysisState`. ASR failures do
not set `ner_status=error`. A transcript appears on this plane only via the
shared importer, which resets/creates state to `pending` as today. ASR queue
execution lives in a separate operational plane:
[ml_asr_job_contract.md](ml_asr_job_contract.md).

## Scope

This contract covers:

- how Django web creates/displays `MeetingAnalysisState`;
- how CLI/import pipeline (and the web NER runner) writes `EntityMention`
  and updates analysis state;
- failure semantics and user-visible errors;
- rerun/reimport rules;
- review readiness and export readiness.

Still deferred beyond the current web ML slice:

- Celery/RQ/Huey until [ADR-012](../decisions/ADR-012-background-job-consumer.md)
  upgrade triggers (`run_db_job_worker` is the local consumer;
  `run_ner_jobs --once` / `run_asr_jobs --once` remain operator fallbacks);
- multi-run comparison UX;
- ASR operational details → [ml_asr_job_contract.md](ml_asr_job_contract.md)
  (not part of this NER lifecycle table).

Primary web NER path is live job creation via `analysis:start_live_meeting_ner`
plus `run_db_job_worker`. Uploaded prediction JSONL via
`analysis:run_meeting_ner` remains available as a POST endpoint (no UI) for
offline/batch imports; prefer CLI `import_ner_predictions` for that workflow.

Permissions remain governed by ADR-006. Status only describes data readiness.

## Lifecycle

```text
pending --> running --> review
                    \-> done
                    \-> error

transcript reimport / force reset --> pending
review actions / recompute --> review | done
failed NER import / runner --> error
```

| Status | Who sets it | User meaning | Review ready | ML export ready |
| --- | --- | --- | --- | --- |
| `pending` | transcript import / reset helper | Transcript exists; current NER result is missing or was reset. | No | No (approved/gold scopes may still export existing curated rows) |
| `running` | `ner_runner` / `import_ner_predictions` (CLI wrapper) | NER write is in progress. | No | No |
| `review` | successful NER import / recompute | Mentions exist and at least one active mention needs human review. | Yes, if user has `can_review_meeting` | Yes, with scope awareness for unreviewed drafts |
| `done` | successful NER import / recompute | Mentions exist and no active mention needs human review. | Queue may be empty | Yes |
| `error` | failed NER import / runner | Last NER attempt failed; show `error_code` + safe `error_message`. | No | No as the last ML run result |

## Touchpoints inventory

| Source | Transition | Required fields | User-visible result |
| --- | --- | --- | --- |
| `import_transcript_json` / shared transcript importer | create/reset -> `pending` | clear errors; `metadata.reset_reason=transcript_import` | Meeting appears pending on Meetings chips / Pipeline |
| `apps/analysis/ner_runner.py` start (`run_ner_predictions_for_meeting`) | any non-running -> `running` | `pipeline_version`, `model_id`, `review_threshold`, `started_at`; clear errors | Pipeline shows Running |
| `apps/analysis/ner_runner.py` success | `running` -> `review`/`done` | `completed_at`, `last_processed_at`; clear errors | Review Queue / Done badges |
| `apps/analysis/ner_runner.py` failure | `running` -> `error` | `error_code`, `error_message`, `completed_at`, `last_processed_at` | Pipeline shows Error + message |
| `import_ner_predictions` | CLI caller of `ner_runner` | same as ner_runner transitions | Same CLI/UX outcomes as service |
| `analysis:run_meeting_ner` (web POST, no UI) | web caller of `ner_runner` (`source="web"`) | same as ner_runner transitions | Flash on redirect target; prefer CLI for offline/batch |
| review actions + `recompute_meeting_ner_status` | `review`/`done` recompute | clear errors; update `last_processed_at` | Meeting moves Review ↔ Done |
| `import_gold_annotations` | no NER status change | gold metadata in `state.metadata` | Gold mentions exportable via `approved`/`gold_only`; not treated as an NER run |
| Meetings list chips / Pipeline board | status counts + gated NER actions + per-meeting next step | scoped via `get_accessible_meetings`; `can_edit_meeting` for forms | Meetings shows All / Needs Review / NER Done / Pending counts; Pipeline is the control panel: primary next step per status; editors see Run/Retry/Rerun; viewers remain readonly; errors use sanitized `error_message` only |

## Allowed transitions

Allowed:

- `pending` -> `running`
- `running` -> `review` | `done` | `error`
- `review` -> `done` | `running` (rerun) | `pending` (transcript force reset)
- `done` -> `review` (new pending mentions / recompute) | `running` (rerun) | `pending` (transcript force reset)
- `error` -> `running` (retry) | `pending` (transcript force reset)

Not allowed as success paths:

- leaving a meeting in `running` after import failure;
- treating gold import as an NER run that invents `running`/`done` without predictions;
- web UI claiming model execution before a runner exists.

## Required fields by transition

### Reset to pending (`mark_ner_pending_for_transcript_import`)

- `ner_status=pending`
- `started_at=null`, `completed_at=null`, `last_processed_at=null`
- `error_code=""`, `error_message=""`
- `metadata.reset_reason` set (default `transcript_import`)

### Mark running (`mark_ner_running`)

- `ner_status=running`
- `pipeline_version`, `review_threshold`
- `model_id` optional
- `started_at=now`
- `completed_at=null`
- `error_code=""`, `error_message=""`
- `metadata.latest_pipeline_version` set to the active run version

### Mark failed (`mark_ner_failed`)

- `ner_status=error`
- `error_code` machine-readable (exception class or code)
- `error_message` human-safe string via `sanitize_ner_error_message`
  (paths redacted, whitespace collapsed, length capped)
- `metadata.raw_error_message` may keep a truncated diagnostic original
- `completed_at=now`, `last_processed_at=now`

### Recompute (`recompute_meeting_ner_status`)

- derived from active mentions:
  - any non-rejected mention with `needs_human_review=True` -> `review`
  - else -> `done`
- clears error fields
- updates `last_processed_at`
- sets `completed_at` if missing

## Failure semantics

- Failed NER import must never remain `running`.
- Persistence of `error_code` / `error_message` is required for Pipeline board display.
- Partial write during a failed atomic import should roll back mention creates; state still moves to `error` outside the atomic block (current command pattern).
- UI shows code + sanitized message; it must not expose secrets, absolute paths, or stack traces.
- Technical originals may live only in `metadata.raw_error_message` for operator diagnostics.

## Rerun / reimport policy

### Transcript reimport

- Reimport without `--force` is blocked when active non-rejected mentions exist.
- Reimport with `--force` rejects/supersedes active mentions, rebuilds turns/segments, and resets state to `pending`.
- After a successful reset, status must not remain `done` / `review` / `error`.

### NER prediction reimport / active run policy

- Shared write-side lives in `apps/analysis/ner_runner.py`; CLI
  `import_ner_predictions` and web `analysis:run_meeting_ner` (POST, no UI)
  are thin callers of that boundary.
- Primary web path: `analysis:start_live_meeting_ner` creates a `NerRunJob`;
  `python manage.py run_db_job_worker` (or `run_ner_jobs --once`) runs the live
  executor, which persists through the same ner_runner / service helpers.
- Duplicate synchronous launch while status is already `running` raises `NerRunAlreadyRunningError`.
- A successful NER import becomes the single active ML run for the meeting.
- Before writing new predictions, `supersede_active_non_gold_mentions`:
  - writes a compact `NerRunHistory` summary for the prior non-gold active run
    (run time, pipeline version, model id, mention count, duration, reason)
  - hard-deletes those mentions (`EntityMentionEvent` rows CASCADE)
  - same prior `pipeline_version` -> reason `superseded_by_reimport`
  - different `pipeline_version` -> reason `superseded_by_new_pipeline_version`
  - then deletes orphan `EntityDictionary` rows (0 active mentions) for the
    meeting's project (and global orphans with 0 active mentions anywhere)
- Gold mentions (`is_gold=True`) are never superseded or deleted by NER reimport.
- Human-rejected mentions (no supersede stamp / not part of an active ML run)
  remain in the database.
- Export `scope=all` returns whatever mentions remain in the database (active +
  gold + human-rejected). Superseded ML-run mentions are **not** retained;
  their history is available only via `NerRunHistory` / the NER runs panel.
- Web list/detail entity counts and category pills count **active (non-rejected)** mentions only.
- Entity Dictionary Mentions column and entity-meetings popup also count **active (non-rejected)** mentions only.
- Meeting entity quotes and speaker quotes panels list **active (non-rejected)** mentions only (aligned with Found Entities × and transcript highlights).
- Inline editor `entity_id` select lists project/global dictionary rows with ≥1
  active mention (anywhere), plus the currently linked entity if any.
- `MeetingAnalysisState.pipeline_version` and `metadata.latest_pipeline_version` point at the current active run.
- Multi-run comparison UI remains deferred; readiness counts only active (non-rejected) mentions.
- Existing DBs with soft-superseded mention rows can be compacted with
  `python manage.py prune_superseded_ner_history` (or the Review Queue
  “Prune NER history” action). See ADR-008 for hygiene stats, permissions,
  and the daily prune timer (not the worker hot loop).

### Gold import

- Gold import does **not** change `ner_status`.
- It writes approved gold mentions and updates metadata:
  - `last_gold_imported_at`
  - `last_gold_version`
  - `last_gold_mentions_imported`
- Gold-only meetings can still be exportable through explicit `approved` / `gold_only` scopes even when status remains `pending`.

## Readiness definitions

Helpers live in `apps/analysis/services.py`.

### Review ready (`is_meeting_ready_for_review`)

True only when:

1. `ner_status == review`
2. there exists at least one non-rejected mention with `needs_human_review=True`

Permission to act still requires `can_review_meeting` (ADR-006).

### ML export ready (`is_meeting_ml_export_ready`)

True when:

1. `ner_status` is `done` or `review`
2. there exists at least one non-rejected mention

### Export ready for a scope (`is_meeting_ready_for_export`)

- For ML-oriented scopes (`non_rejected`, `all`): require `is_meeting_ml_export_ready` for CTA readiness.
- For curated scopes (`approved`, `gold_only`): ready if matching rows exist, even if NER status is `pending`/`error`.
- Object visibility / export permission remains ADR-006: any user who can view a meeting may export allowed scopes.

`pending` / `running` / `error` are not ML-ready for Pipeline export CTAs.

## Responsibility split

| Layer | Owns |
| --- | --- |
| Web (Django views/templates) | Display statuses, readiness CTAs, scoped lists; trigger import / NER only through shared services (Web ML MVP) |
| CLI import commands | Thin wrappers around shared importers / `ner_runner` |
| `apps/analysis/ner_runner.py` | Synchronous NER prediction import / runner boundary |
| `apps/analysis/services.py` | Canonical state transitions and readiness checks |
| Future model executor | Produce predictions, then call `ner_runner` / the same service API |

## Canonical command flow

```text
python manage.py import_transcript_json transcript.json --project "X" --sample-id sample_001
  -> MeetingAnalysisState.pending

python manage.py import_ner_predictions predictions.jsonl --meeting-id <uuid> --pipeline-version ner-v1
  -> running during import
  -> review when any active mention needs human review
  -> done when no active mention needs human review
  -> error when import fails

python manage.py import_gold_annotations gold.jsonl --gold-version v2
  -> gold mentions + metadata only; ner_status unchanged

# Human review then:
  approve/reject/change mentions
  -> recompute_meeting_ner_status -> review | done

# Export:
  web meeting export or export_entity_dataset with scope approved|non_rejected|gold_only|all
```

## Invariants

1. Status describes data readiness; permissions describe who may act (ADR-006).
2. Failed NER import never leaves `running`.
3. Gold import is not an NER run.
4. A successful NER import supersedes all previous active non-gold mentions
   (summary in `NerRunHistory` + hard-delete); gold is preserved.
5. User-visible `error_message` is sanitized; diagnostics may stay in metadata only.
6. Web upload / Run NER use the same helpers and readiness rules as CLI —
   never a parallel status model. Primary web path is `NerRunJob` +
   `run_db_job_worker`; JSONL upload is an advanced fallback only.

## Future runner boundary

The minimal synchronous boundary is implemented in
`apps/analysis/ner_runner.py` (`run_local_ner_for_meeting` /
`run_ner_predictions_for_meeting`). See
[ml_runner_interface.md](ml_runner_interface.md) and
[web_ml_mvp_roadmap.md](../roadmap/web_ml_mvp_roadmap.md). Any caller
(CLI, web POST, or later worker) must use that boundary (or the same
service helpers it wraps: `start_ner_run` / `finish_ner_run` /
`mark_ner_failed` / `supersede_active_non_gold_mentions`) and must not
fork readiness definitions.
