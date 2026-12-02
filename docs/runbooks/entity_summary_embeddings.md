# EntitySummary embeddings (pgvector)

Local text vectors for `EntitySummary.summary_text`. Cohort pins live in `configs/embedding_cohort.yaml`.

## Prerequisites

- PostgreSQL 16 **with pgvector**: `docker compose up -d --wait db` after
  pulling `pgvector/pgvector:pg16`. If an existing volume was created from
  vanilla `postgres:16-alpine`, recreate the **container** onto the new image
  (`docker compose up -d --force-recreate db`) so `CREATE EXTENSION vector`
  can succeed. Recreate the volume (`docker compose down -v`) only if the
  extension still cannot be created; that is destructive.
- Web deps include `pgvector` and `PyYAML`. Encoding jobs need the full ML env
  (`sentence-transformers` from `requirements.txt`).
- Hugging Face cache: set `HF_HOME` or rely on the default hub cache. Do not
  commit model files (`models/` is gitignored).

## Pinned model

Production cohort `e5-large-query-l2-v1` loads
`intfloat/multilingual-e5-large` at commit
`3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3` with prefix `query: `, L2
normalization, and tokenizer-head truncation at 512 tokens.

Canonical device is **CPU/float32**. Override only explicitly:

```bash
ENTITY_EMBEDDING_DEVICE=cpu    # default, also used for benchmark
ENTITY_EMBEDDING_DEVICE=mps    # Apple Silicon operational
ENTITY_EMBEDDING_DEVICE=cuda
```

`auto` is treated as CPU so accelerators cannot replace the canonical device
silently.

## Jobs

After `apply_entity_summaries()` the project gets (or reuses) an
`EntityEmbeddingRunJob`. The supervised worker claims it:

```bash
python manage.py run_db_job_worker --once
python manage.py run_entity_embedding_jobs --once
```

Operator backfill (enqueue only, no synchronous encode):

```bash
python manage.py backfill_entity_summary_embeddings --dry-run
python manage.py backfill_entity_summary_embeddings --project <uuid>
python manage.py backfill_entity_summary_embeddings
```

## Kill-switch

Stops **new** jobs. Does not delete vectors or cancel a running job.

- Registry: `embedding_candidates.<id>.enqueue_enabled: false` or production
  `defaults.embedding.enqueue_enabled: false`
- Operational: `ENTITY_EMBEDDING_DISABLED_PROJECT_IDS=<uuid>,<uuid>`

Diagnostics print the block reason.

## Coverage, truncation, HNSW

```bash
python manage.py diagnose_entity_summary_embeddings
python manage.py diagnose_entity_summary_embeddings --project <uuid>
```

Truncation is recorded per row (`embedding_input_truncated`,
`embedding_source_token_count`). Changing only the tail of a long summary
changes `embedding_source_text_hash` even when the truncated model input is
unchanged, so the row is stale.

HNSW is **off** by default. Enable after volume and `EXPLAIN (ANALYZE, BUFFERS)`
show exact scan above `ENTITY_EMBEDDING_EXACT_SCAN_P95_MS` (default 50ms):

```bash
python manage.py enable_entity_summary_embedding_hnsw --dry-run
python manage.py enable_entity_summary_embedding_hnsw --force
```

Default minimum non-null vectors: `ENTITY_EMBEDDING_HNSW_MIN_ROWS=10000`.

Acceptance for a cohort: 100% **current** embeddings in scope, or failed rows listed and excluded.

## Partial failure and rerun

Successful batches persist even if later rows fail. The job ends `failed` with
`metadata.failed_rows` (summary ids and error codes, no summary text). A new
job skips current cohort+hash rows and retries the rest.

## Changing cohort

1. Add a new candidate with a new id and pinned SHA.
2. Run the CPU benchmark; require gates.
3. Point `defaults.embedding.production_cohort_id` at the new id (schema
   dimensions must match `vector(1024)` or ship a migration).
4. Backfill. Old vectors stay in the column but
   `current_embeddings_queryset()` ignores them.

## Benchmark

```bash
python -m src.embeddings.benchmark --cohort e5-large-query-l2-v1 --encoder sentence-transformers --device cpu
```
