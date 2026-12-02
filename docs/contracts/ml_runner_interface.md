# ML Runner Interface (Prep → Web MVP → Web ASR)

## Status

Accepted as a preparation contract after the Day 6–7 ML state bridge.
**Web ML MVP** (transcript JSON + live NER), **Web ML UI Stabilization**, and
**Web ASR** are done. This prep contract covers both the NER and ASR local job
paths; living product status lives in
[web_ml_mvp_roadmap.md](../roadmap/web_ml_mvp_roadmap.md).

Web may trigger transcript import, ASR execution, and NER execution, but must
still use the shared importer / service helpers and
[ml_state_contract.md](ml_state_contract.md) for NER readiness. ASR operational
semantics live in [ml_asr_job_contract.md](ml_asr_job_contract.md).

## Goal

When ASR or NER runs from the web (or a later worker), it reuses the existing
transcript import and NER state helpers. Web does not invent a second NER
lifecycle; ASR becomes another caller that feeds the same importer, and NER
remains another caller of the runner boundary in `apps/analysis/ner_runner.py`.

CLI `import_ner_predictions` is a thin wrapper around that NER service. Offline
`AudioTranscriber` and web ASR converge on the same transcript import path.

The **Web NER Executor MVP** introduced the `NerRunJob` model and the
`run_ner_jobs` management command. **Web ASR** mirrors that pattern with
`AsrRunJob` and `run_asr_jobs`. [ADR-012](../decisions/ADR-012-background-job-consumer.md)
adds the supervised consumer `run_db_job_worker`, which reuses those claim /
execute boundaries (local DB runner; not a remote HTTP runner).

## Non-goals (still deferred)

- No Celery / RQ / Huey (until ADR-012 upgrade triggers)
- No deployment-grade worker monitoring
- No multi-model selection UI
- No multi-run comparison UI
- ASR uses local `AsrRunJob` + `run_db_job_worker` / `run_asr_jobs --once` only — not a remote HTTP / cloud ASR runner

## In scope

### Web ML MVP (done)

- Browser upload of **canonical transcript JSON** (same importer as CLI)
- Web `Run NER` / `Retry` / `Rerun` via `analysis:start_live_meeting_ner`
  (creates `NerRunJob`; `run_db_job_worker` claims it; `run_ner_jobs --once`
  remains an operator fallback)
- Minimal local execution (DB job runner; no Celery/RQ)

### Web ASR (done)

- Browser audio upload into a meeting stub under `MEDIA_ROOT`
- Web `Run ASR` / `Retry` via queued `AsrRunJob`; `run_db_job_worker` claims
  it (`run_asr_jobs --once` is the operator fallback)
- `asr_executor` → `AudioTranscriber` (+ diarization default) → canonical JSON →
  shared transcript import into the stub meeting
- JSON transcript import remains **Advanced** fallback on Upload

## Responsibility split

| Layer | Owns |
| --- | --- |
| Web audio upload | Permission-gated save to `MEDIA_ROOT`; create Meeting stub; create `AsrRunJob` |
| `run_db_job_worker` / `run_asr_jobs --once` | Claim job; call `asr_executor`; never leave job stuck `running` |
| `asr_executor` | `AudioTranscriber` (+ diarization default) → canonical JSON → `import_transcript_into_meeting` |
| Shared transcript importer | Segments/turns/speakers; `mark_ner_pending_for_transcript_import` |
| Web (`analysis:start_live_meeting_ner`) | Permission-gated POST; create `NerRunJob`; map duplicate/active errors to messages |
| Web (`analysis:run_meeting_ner`) | POST-only (no UI): validate uploaded JSONL; call ner_runner with `source="web"` |
| CLI (`import_ner_predictions`) | Thin wrapper: load JSONL, resolve meeting, call ner_runner, map `NerRunError` → `CommandError` |
| Local NER runner (`run_db_job_worker` / `run_ner_jobs --once`) | Claim queued jobs; call live executor; never leave job/meeting stuck running |
| `apps/analysis/ner_runner.py` | Synchronous write-side boundary: load/resolve/run predictions, duplicate-running guard |
| `apps/analysis/services.py` | Canonical NER transitions and readiness helpers |
| Live NER executor (`ner_executor.py`) | LM Studio / provider adapter → prediction dicts → ner_runner |

Details of ASR job fields, statuses, and acceptance:
[ml_asr_job_contract.md](ml_asr_job_contract.md).
NER readiness unchanged: [ml_state_contract.md](ml_state_contract.md).

## Implemented service boundary (NER)

Canonical synchronous API lives in `apps/analysis/ner_runner.py`:

- `load_ner_predictions_from_jsonl(path)`
- `resolve_meeting_for_predictions(predictions, meeting_id=None)`
- `run_ner_predictions_for_meeting(meeting, predictions, pipeline_version=..., ...)`
- `run_local_ner_for_meeting(meeting, prediction_source=..., pipeline_version=..., ...)`

Domain errors:

- `NerRunError` — invalid input / unmatched turns / empty import / category errors
- `NerRunAlreadyRunningError` — duplicate synchronous launch while status is `running`

## Service API the NER runner must use

`ner_runner` (and any future model executor) must use these entrypoints from
`apps/analysis/services.py`:

1. `start_ner_run(meeting, pipeline_version=..., model_id=..., review_threshold=...)`
   - wraps `mark_ner_running`
   - sets status to `running`
   - records `metadata.latest_pipeline_version`
2. Write `EntityMention` rows for the meeting (and related dictionary links)
3. Before writing, call `supersede_active_non_gold_mentions(meeting, pipeline_version=...)`
   so the new import becomes the single active ML run
4. On success: `finish_ner_run(meeting, success=True)`
   - wraps `recompute_meeting_ner_status` -> `review` or `done`
5. On failure: `finish_ner_run(meeting, success=False, exc_or_code=...)`
   or directly `mark_ner_failed(meeting, exc)`
   - never leave the meeting in `running`
   - store sanitized `error_message` for UI

Gold import remains outside the runner path and must not invent NER statuses.

## Active run policy (MVP)

- One active ML run per meeting after a successful NER write.
- Active = non-rejected, non-gold mentions from the latest successful import.
- Cross-version imports supersede previous active non-gold drafts.
- Gold mentions are preserved across reruns.
- Readiness helpers continue to ignore rejected rows.
- Duplicate launch while `ner_status=running` is rejected with `NerRunAlreadyRunningError`
  (no overlapping synchronous write).
- Separately: at most one active `AsrRunJob` (`queued`/`running`) per meeting
  (see [ml_asr_job_contract.md](ml_asr_job_contract.md)).

## Suggested call shape

```text
# preferred callers (CLI / web POST):
run_local_ner_for_meeting(meeting, prediction_source=..., pipeline_version=...)
  # or run_ner_predictions_for_meeting(meeting, predictions, ...)
  -> start_ner_run(...)
  -> supersede_active_non_gold_mentions(...)
  -> persist EntityMention rows
  -> finish_ner_run(success=True)

# or on failure inside the boundary:
mark_ner_failed(meeting, exc)  # never leave running
```

`python manage.py import_ner_predictions` and `analysis:start_live_meeting_ner`
are the primary callers of the NER boundary. Web creates a `NerRunJob`;
`run_db_job_worker` claims it (`python manage.py run_ner_jobs --once` remains
an operator fallback after stopping the daemon).
Live LLM/LM Studio execution is handled via `apps/analysis/ner_executor.py`
which adapts DB turns to the existing writer contract.

Landed ASR shape (Web ASR):

```text
web upload / start_meeting_asr
  -> AsrRunJob(queued)
  -> run_db_job_worker (or run_asr_jobs --once)
  -> asr_executor (AudioTranscriber + diarization)
  -> import_transcript_into_meeting
  -> MeetingAnalysisState.pending
```

## Web contract evolution

| Phase | Web behavior |
| --- | --- |
| Bridge (done) | Honest Upload / Pipeline + Meetings status chips; status display only |
| Web ML MVP (done) | Upload transcript JSON; Run NER / Retry / Rerun via `NerRunJob` and local runner; Pipeline shows one actionable next step per meeting |
| Web ML UI Stabilization (done) | Live NER primary CTA; JSONL demoted to Advanced; copy/status/rerun polish; orphan cleanup; Dashboard → Meetings chips. Multi-role: automated HTTP tests; manual UI smoke was PM-only |
| Web ASR (done) | Browser audio upload; `AsrRunJob` + `run_asr_jobs` + `asr_executor` into the same transcript + NER loop; JSON import remains Advanced fallback |
| Background worker (done, ADR-012) | Supervised `run_db_job_worker`; HTMX status polling; no user-facing Process step |
| Later | Celery/RQ only if ADR-012 upgrade triggers fire; deployment-grade monitoring |

UX is one confirmed Start POST. The worker claims the job; the page polls
`queued → running → succeeded/failed`. Confirm remains the cancel affordance.
Typed `run_*_jobs --once` commands are operator fallbacks after stopping the
daemon. See [web_ml_mvp_roadmap.md](../roadmap/web_ml_mvp_roadmap.md)
(“Live NER confirm”, “Background worker”) and
[background_job_worker.md](../runbooks/background_job_worker.md).

- Permissions stay under ADR-006.
- Adding a queue later must not require changing readiness definitions in
  [ml_state_contract.md](ml_state_contract.md).
