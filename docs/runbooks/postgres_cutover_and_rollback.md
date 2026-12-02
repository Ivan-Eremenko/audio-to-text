# PostgreSQL cutover and rollback

Local SQLite → PostgreSQL 16 cutover for the Django web contour. pgvector is
**required** for current `EntitySummary.embedding` (`vector(1024)`). Use the
Compose image `pgvector/pgvector:pg16`. See
[entity_summary_embeddings.md](entity_summary_embeddings.md).

## Requirements

- Docker with Compose v2 (`docker compose`)
- Project venv with `requirements-web.txt` + `requirements-dev.txt`
  (`psycopg2-binary`, `django-environ`)
- Free host port **5432**, or `POSTGRES_PORT` set to a free port (match it in
  `DATABASE_URL`)
- PostgreSQL role with **CREATEDB** for pytest-django (`test_audiototext`).
  The Compose user `audiototext` is a superuser, which is enough.

Default URL:

```text
postgres://audiototext:audiototext@localhost:5432/audiototext
```

If `POSTGRES_PORT=5433`, use `localhost:5433` in `DATABASE_URL`.

Optional browser UI (Adminer, loopback only):

```bash
docker compose --env-file /dev/null up -d --wait adminer
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) (or `ADMINER_PORT`).
CLI remains `docker compose exec db psql -U audiototext -d audiototext`.

| Field | Value |
|---|---|
| System | PostgreSQL |
| Server | `db` |
| Username | `audiototext` |
| Password | `audiototext` |
| Database | `audiototext` |

Server `db` is DNS on the Compose bridge network `audiototext`. Host access
uses the published loopback ports, not that network.

## Cutover

Run from the repository root. Do **not** `loaddata` into a database that
already has application rows. On retry: drop/create (or `flush`) then
`migrate` + `loaddata` again.

### 1. Backup SQLite and start Postgres

```bash
cp db.sqlite3 db.sqlite3.backup_pre_postgres
docker compose --env-file /dev/null up -d --wait db
```

`--env-file /dev/null` avoids Compose interpolating `$` inside Django `.env`
(`SECRET_KEY`). If host port 5432 is taken: `POSTGRES_PORT=5433 docker compose up -d --wait db`.

`db.sqlite3.backup_pre_postgres` is gitignored.

### 2. Schema on an empty PostgreSQL database

```bash
export DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext
python manage.py migrate
python manage.py check --database default
```

Confirm tables, unique constraints (including partial), and check constraints
exist.

`migrate` on an empty database is safe for data migrations:
`projects.0003_seed_project_roles` is a no-op without projects;
`meetings.0003` sample_id backfill is a no-op without meetings.
`Project.save()` / `ensure_project_roles` is not called during `loaddata`
(`save_base(raw=True)`).

### 3. Dump SQLite and load PostgreSQL

The SQLite path in `DATABASE_URL` must be `BASE_DIR / db.sqlite3`. A relative
`sqlite:///db.sqlite3` depends on cwd. For dump, either unset `DATABASE_URL`
(settings default is the absolute `BASE_DIR` path) **or** pass an absolute URI
with **four** slashes:

```bash
SQLITE_URL="sqlite:////$(pwd)/db.sqlite3"

DATABASE_URL="$SQLITE_URL" python manage.py dumpdata \
  --natural-foreign --natural-primary \
  -e contenttypes -e auth.Permission -e sessions -e admin.LogEntry \
  --indent 2 -o /tmp/sqlite_data_dump.json

DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext \
  python manage.py loaddata /tmp/sqlite_data_dump.json
```

Dump exclusions:

- `contenttypes` — created by `migrate` / `post_migrate`; dump causes PK clashes
- `auth.Permission` — same. M2M `user_permissions` with `--natural-foreign`
  serializes as natural keys (`app_label`, `codename`), so excluding Permission
  is safe
- `sessions.Session` — ephemeral; not part of the working contour
- `admin.LogEntry` — not needed; without exclusion it pulls ContentType/User FKs
  and clutters retries

`--natural-primary` omits PKs for models that define `natural_key` (including
`core.User`). `loaddata` then assigns new UUIDs; FKs stay consistent because
`--natural-foreign` serializes those relations by natural key. Row counts still
match; PK identity for User is not preserved. Verification falls back to unique
fields (email) for those rows.

### 4. Sequence reset (integer PKs only)

Almost all PKs are `UUIDField`. Reset only integer / `BigAutoField` tables
(`DEFAULT_AUTO_FIELD = BigAutoField`):

- `diarization.SpeakerTurnSegment` (`speaker_turn_segments`) — the only
  application model without an explicit UUID PK
- implicit M2M integer PKs: `users_groups`, `users_user_permissions`
  (and `auth_group` if groups were dumped)

If `psql` is not on `PATH`, pipe SQL into the Compose container instead of
`dbshell`:

```bash
DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext \
  python manage.py sqlsequencereset diarization core auth | \
docker compose exec -T db psql -U audiototext -d audiototext
```

From `sqlsequencereset` output, execute statements only for the tables above;
skip UUID tables.

### 5. Verify counts, constraints, JSON, media paths

```bash
DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext \
  python manage.py verify_postgres_cutover \
    --sqlite db.sqlite3.backup_pre_postgres
```

The command compares **exact** row counts (not “at least N”), named partial
unique / check constraints, `unique_together` coverage, JSON samples, datetime
UTC instants, and media path existence. Missing files are warnings (legacy
holes are allowed) unless `--strict-media` is passed.

Historical snapshot sizes such as 5 / 5 / 845 / 710 are orientation only;
re-count from the SQLite source before cutover.

### 6. Switch `.env`

Set:

```text
DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext
```

(or the `POSTGRES_PORT` variant). Restart `runserver`.

### Retry after a failed load

Do **not** `loaddata` on top of existing rows.

```bash
docker compose exec db \
  psql -U audiototext -d postgres -c "DROP DATABASE audiototext;"
docker compose exec db \
  psql -U audiototext -d postgres -c "CREATE DATABASE audiototext OWNER audiototext;"
DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext \
  python manage.py migrate
DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext \
  python manage.py loaddata /tmp/sqlite_data_dump.json
```

Alternatively: `flush`, then `migrate` + `loaddata`.

## Tests

```bash
pip install -r requirements-web.txt -r requirements-dev.txt
DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext \
  python manage.py check
DATABASE_URL=postgres://audiototext:audiototext@localhost:5432/audiototext \
  pytest -q -m "not ml"
```

pytest-django creates `test_audiototext`; the role needs **CREATEDB**.

Existing pytest does **not** prove concurrent `select_for_update`. That is
covered separately in `tests/test_postgres_job_claim.py` (skipped on SQLite).
The same file also re-checks partial unique constraints on active ASR / NER /
EntitySummary jobs.

Term: **partial unique constraints**, not “partial indexes”.

## Smoke (UI)

After switching `.env`:

1. Log in
2. Meetings list and meeting detail
3. Telemost / audio ingest still works
4. Queue a NER / ASR / EntitySummary job (status becomes `queued`)

## Rollback

1. Stop `runserver`
2. In `.env`, remove `DATABASE_URL` or set the SQLite default
   (`sqlite:////<BASE_DIR>/db.sqlite3`)
3. If the SQLite file was damaged, restore `db.sqlite3.backup_pre_postgres`
   over `db.sqlite3`
4. Start the server and check login / list / detail

Compose Postgres can stay running; the app simply stops using it.
