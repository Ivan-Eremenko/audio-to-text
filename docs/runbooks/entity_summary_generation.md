# EntitySummary generation (local LLM)

## Prerequisites

- oMLX running with an OpenAI-compatible API
  (`LLM_BASE_URL`, default `http://127.0.0.1:8001/v1`); LM Studio
  (`LM_STUDIO_BASE_URL`, default `http://127.0.0.1:1234/v1`) is the automatic fallback
- At least one model in READY/loaded state, **or** set `ENTITY_SUMMARY_MODEL`
- Mentions reviewed (or pass `--include-unreviewed` on CLI)
- Prefer running entity name normalize (`normalize_entities_perplexity`) first

## CLI (sync)

Dry-run (export → LLM → validate, no DB writes):

```bash
python manage.py generate_entity_summaries --meeting <uuid> --dry-run
```

Apply (replace EntitySummary rows for the meeting):

```bash
python manage.py generate_entity_summaries --meeting <uuid> --apply
```

Options:

- `--include-unreviewed` — include `needs_human_review=True` mentions
- `--model <id>` — override local LLM model
- `--chunk-size N` — speaker-entity groups per request (default 1)

## UI (async DB job)

On the meeting detail page, Found Entities row:

1. **Summarize** — choose categories/model on the start form, confirm, and
   queue an `EntitySummaryRunJob` (`queued`). The background worker runs it.
   There is no **Process summaries** button.
2. While `queued`/`running`, the status fragment polls every 3s and shows
   **Running… N/M chunks** when counters are available.
3. On success the page refreshes once. **Summaries report** on the detail page
   is rebuilt from `MeetingAnalysisState.metadata['entity_summary']` (not from
   a session flash).

Permissions: `can_edit_meeting`. Mentions scope: reviewed only
(`include_unreviewed=False`).

Keep `run_db_job_worker` running (full ML env, local LLM reachable). A successful
apply enqueues a project-scoped `EntityEmbeddingRunJob` (see
[entity_summary_embeddings.md](entity_summary_embeddings.md)). Operator
fallback after stopping the daemon:

```bash
python manage.py run_entity_summary_jobs --once
python manage.py run_entity_summary_jobs --once --limit 3
```

See [background_job_worker.md](background_job_worker.md).

## Notes

- Conversation window per mention: **2 preceding** + **3 following** `SpeakerTurn`s
  (any speaker), relative to the turn that contains the entity. The anchor turn
  itself is `turn_excerpt` and is not duplicated in the neighbor lists. At meeting
  edges, fewer neighbors are sent. Summaries should reflect clarifications or
  resolutions that appear inside this window.
- Does **not** create/update `MeetingSummary` (ADR-009). Meeting context is a
  separate job: [meeting_context_generation.md](meeting_context_generation.md).
- Does **not** create `contradiction_candidates`. The stub table from 0.1.0 stays empty unless older code wrote it.
- Audit payload is stored in `MeetingAnalysisState.metadata['entity_summary']`
  (includes `ui_report` after a successful apply).
- Legacy stub `generate_summaries_for_meeting` may still exist for tests;
  production EntitySummary quality path is the local LLM pipeline / UI job.
