"""Compare a SQLite snapshot with the current (PostgreSQL) database after cutover."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from django.apps import apps
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import connection
from django.db.models import UUIDField
from django.utils.dateparse import parse_datetime

COUNT_MODELS = [
    "core.User",
    "core.UserSocialAccount",
    "core.UserRoleAssignment",
    "core.AppRole",
    "projects.Project",
    "projects.ProjectMembership",
    "projects.ProjectMemberRole",
    "meetings.Meeting",
    "meetings.Speaker",
    "meetings.MeetingSpeaker",
    "meetings.AsrRunJob",
    "diarization.DiarizationRun",
    "diarization.TranscriptSegment",
    "diarization.SpeakerTurn",
    "diarization.SpeakerTurnSegment",
    "diarization.SpeakerAudioSample",
    "analysis.EntityDictionary",
    "analysis.MeetingAnalysisState",
    "analysis.NerRunJob",
    "analysis.EntitySummaryRunJob",
    "analysis.EntityEmbeddingRunJob",
    "analysis.EntityMention",
    "analysis.EntityMentionEvent",
    "analysis.EntitySummary",
    "analysis.MeetingSummary",
    "analysis.ContradictionCandidate",
    "analysis.NerRunHistory",
]

JSON_FIELDS = [
    ("core.User", "external_refs"),
    ("core.UserSocialAccount", "metadata"),
    ("meetings.Speaker", "external_refs"),
    ("meetings.Meeting", "pipeline_metadata"),
    ("meetings.MeetingSpeaker", "cluster_metadata"),
    ("meetings.AsrRunJob", "metadata"),
    ("diarization.DiarizationRun", "params"),
    ("diarization.DiarizationRun", "metrics"),
    ("diarization.DiarizationRun", "training_metadata"),
    ("diarization.TranscriptSegment", "raw_payload"),
    ("analysis.EntityDictionary", "aliases"),
    ("analysis.MeetingAnalysisState", "metrics"),
    ("analysis.MeetingAnalysisState", "metadata"),
    ("analysis.NerRunJob", "metadata"),
    ("analysis.EntitySummaryRunJob", "metadata"),
    ("analysis.EntityEmbeddingRunJob", "metadata"),
    ("analysis.EntityMention", "raw_payload"),
    ("analysis.EntityMentionEvent", "field_changes"),
    ("analysis.EntityMentionEvent", "metadata"),
    ("analysis.EntitySummary", "source_refs"),
    ("analysis.MeetingSummary", "prompt_metadata"),
]

DATETIME_FIELDS = [
    ("core.User", "created_at"),
    ("meetings.Meeting", "created_at"),
    ("analysis.EntityMention", "created_at"),
]

NAMED_CONSTRAINTS = [
    "uniq_active_ner_job_per_meeting",
    "uniq_active_asr_job_per_meeting",
    "uniq_active_entity_summary_job_per_meeting",
    "uniq_active_entity_embedding_job_per_project",
    "uniq_global_entity_dictionary_name_category",
    "uniq_entity_dictionary_project_name_category",
    "entity_summary_meeting_speaker_entity_uniq",
    "uniq_ner_run_history_meeting_run_pipe",
    "ner_job_review_threshold_range",
    "ner_job_context_window_nonnegative",
    "ner_job_context_mode_valid",
    "ner_job_history_full_threshold_positive",
    "ner_job_history_recent_full_positive",
    "ner_job_history_recent_lt_full",
]

UNIQUE_TOGETHER = [
    ("core.UserSocialAccount", ("provider", "external_id")),
    ("core.UserRoleAssignment", ("user", "role")),
    ("projects.ProjectMemberRole", ("project", "code")),
    ("projects.ProjectMembership", ("project", "user")),
    ("diarization.SpeakerTurn", ("meeting", "source_turn_id")),
    ("diarization.SpeakerTurnSegment", ("speaker_turn", "transcript_segment")),
]

MEDIA_MEETING_FIELDS = (
    "audio_file_path",
    "transcript_json_path",
    "telemost_txt_path",
)


def _model(label: str):
    return apps.get_model(label)


def _pk_column(model) -> str:
    return model._meta.pk.column


def _coerce_pk(model, pk):
    """SQLite often stores UUID PKs as 32-char hex; PostgreSQL/Django use hyphenated UUID."""
    if pk is None:
        return None
    if isinstance(model._meta.pk, UUIDField):
        if isinstance(pk, uuid.UUID):
            return pk
        return uuid.UUID(str(pk))
    return pk


def _get_pg_object(model, sqlite_conn: sqlite3.Connection, pk):
    """
    Fetch the PostgreSQL row for a SQLite PK.

    ``dumpdata --natural-primary`` omits PKs for models with ``natural_key``
    (e.g. ``core.User``), so loaddata assigns new UUIDs. Fall back to unique
    business keys from the SQLite row (email, etc.).
    """
    try:
        return model.objects.get(pk=_coerce_pk(model, pk))
    except (model.DoesNotExist, ValueError, TypeError):
        pass
    table = model._meta.db_table
    pk_col = _pk_column(model)
    row = sqlite_conn.execute(
        f'SELECT * FROM "{table}" WHERE "{pk_col}" = ?', (pk,)
    ).fetchone()
    if row is None:
        raise model.DoesNotExist
    payload = dict(row)
    for field in model._meta.fields:
        if field.primary_key or not field.unique:
            continue
        value = payload.get(field.column)
        if value in (None, ""):
            continue
        try:
            return model.objects.get(**{field.attname: value})
        except model.DoesNotExist:
            continue
    raise model.DoesNotExist


def _same_utc_instant(left: datetime | None, right: datetime | None) -> bool:
    """dumpdata JSONEncoder keeps millisecond precision; compare at 1ms resolution."""
    if left is None and right is None:
        return True
    if left is None or right is None:
        return False
    return abs((left - right).total_seconds()) < 0.001


def _sqlite_count(conn: sqlite3.Connection, table: str) -> int:
    cur = conn.execute(f'SELECT COUNT(*) FROM "{table}"')
    return int(cur.fetchone()[0])


def _load_json(value):
    if value is None or value == "":
        return None
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        return json.loads(value)
    return value


def _json_canon(value) -> str:
    return json.dumps(_load_json(value), sort_keys=True, default=str)


def _parse_dt(value) -> datetime | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        dt = value
    else:
        text = str(value).strip().replace(" ", "T", 1)
        dt = parse_datetime(text)
        if dt is None:
            raise ValueError(f"unparseable datetime: {value!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _resolve_media_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return Path(settings.MEDIA_ROOT) / raw


def _unique_covers(table: str, columns: list[str]) -> bool:
    wanted = set(columns)
    with connection.cursor() as cursor:
        constraints = connection.introspection.get_constraints(cursor, table)
    for spec in constraints.values():
        if not spec.get("unique"):
            continue
        cols = spec.get("columns") or []
        if set(cols) == wanted:
            return True
    return False


class Command(BaseCommand):
    help = (
        "Compare exact row counts, named constraints, JSON/datetime samples, "
        "and media paths between a SQLite snapshot and the current database."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--sqlite",
            required=True,
            help="Path to the SQLite snapshot (e.g. db.sqlite3.backup_pre_postgres).",
        )
        parser.add_argument(
            "--sample-limit",
            type=int,
            default=15,
            help="Max non-empty JSON/datetime rows to compare per field (default: 15).",
        )
        parser.add_argument(
            "--strict-media",
            action="store_true",
            help="Treat missing media files as a hard failure (default: warning).",
        )

    def handle(self, *args, **options):
        if connection.vendor != "postgresql":
            raise CommandError(
                "verify_postgres_cutover must run against PostgreSQL "
                f"(current vendor: {connection.vendor})."
            )

        sqlite_path = Path(options["sqlite"]).expanduser().resolve()
        if not sqlite_path.is_file():
            raise CommandError(f"SQLite snapshot not found: {sqlite_path}")

        sample_limit = options["sample_limit"]
        if sample_limit < 1:
            raise CommandError("--sample-limit must be >= 1.")

        sqlite_conn = sqlite3.connect(str(sqlite_path))
        sqlite_conn.row_factory = sqlite3.Row
        failures: list[str] = []
        warnings: list[str] = []

        try:
            self._check_counts(sqlite_conn, failures)
            self._check_named_constraints(failures)
            self._check_unique_together(failures)
            self._check_json(sqlite_conn, sample_limit, failures)
            self._check_datetimes(sqlite_conn, sample_limit, failures)
            self._check_media(warnings, failures, strict=options["strict_media"])
            self._check_pgvector(failures)
        finally:
            sqlite_conn.close()

        for warning in warnings:
            self.stdout.write(self.style.WARNING(warning))

        if failures:
            for item in failures:
                self.stderr.write(self.style.ERROR(item))
            raise CommandError(
                f"Cutover verification failed ({len(failures)} error(s))."
            )

        self.stdout.write(self.style.SUCCESS("Cutover verification passed."))

    def _check_counts(self, sqlite_conn, failures: list[str]) -> None:
        self.stdout.write("Row counts (SQLite → PostgreSQL):")
        for label in COUNT_MODELS:
            model = _model(label)
            table = model._meta.db_table
            sqlite_n = _sqlite_count(sqlite_conn, table)
            pg_n = model.objects.count()
            mark = "OK" if sqlite_n == pg_n else "MISMATCH"
            self.stdout.write(f"  {label} ({table}): {sqlite_n} → {pg_n} [{mark}]")
            if sqlite_n != pg_n:
                failures.append(
                    f"count mismatch {label}: sqlite={sqlite_n} postgres={pg_n}"
                )

    def _check_named_constraints(self, failures: list[str]) -> None:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT conname FROM pg_constraint WHERE conname = ANY(%s)
                UNION
                SELECT indexname FROM pg_indexes WHERE indexname = ANY(%s)
                """,
                [NAMED_CONSTRAINTS, NAMED_CONSTRAINTS],
            )
            found = {row[0] for row in cursor.fetchall()}
        missing = [name for name in NAMED_CONSTRAINTS if name not in found]
        self.stdout.write(
            f"Named constraints: {len(found)}/{len(NAMED_CONSTRAINTS)} present."
        )
        if missing:
            failures.append("missing PostgreSQL constraints: " + ", ".join(missing))

    def _check_unique_together(self, failures: list[str]) -> None:
        self.stdout.write("unique_together coverage:")
        for label, field_names in UNIQUE_TOGETHER:
            model = _model(label)
            columns = [model._meta.get_field(name).column for name in field_names]
            ok = _unique_covers(model._meta.db_table, columns)
            mark = "OK" if ok else "MISSING"
            self.stdout.write(f"  {label} {tuple(field_names)} [{mark}]")
            if not ok:
                failures.append(
                    f"unique constraint missing on {label} columns {columns}"
                )

    def _check_json(self, sqlite_conn, sample_limit: int, failures: list[str]) -> None:
        self.stdout.write("JSON field samples:")
        for label, field_name in JSON_FIELDS:
            model = _model(label)
            field = model._meta.get_field(field_name)
            table = model._meta.db_table
            pk_col = _pk_column(model)
            sql = (
                f'SELECT "{pk_col}", "{field.column}" FROM "{table}" '
                f'WHERE "{field.column}" IS NOT NULL '
                f"AND CAST(\"{field.column}\" AS TEXT) NOT IN ('', 'null', '{{}}', '[]') "
                f"LIMIT {int(sample_limit)}"
            )
            compared = 0
            for row in sqlite_conn.execute(sql):
                pk, raw = row[0], row[1]
                try:
                    obj = _get_pg_object(model, sqlite_conn, pk)
                except model.DoesNotExist:
                    failures.append(
                        f"{label} pk={pk} missing on PostgreSQL (JSON check)"
                    )
                    continue
                pg_value = getattr(obj, field_name)
                try:
                    if _json_canon(raw) != _json_canon(pg_value):
                        failures.append(f"JSON mismatch {label}.{field_name} pk={pk}")
                except (TypeError, ValueError) as exc:
                    failures.append(
                        f"JSON parse error {label}.{field_name} pk={pk}: {exc}"
                    )
                compared += 1
            self.stdout.write(f"  {label}.{field_name}: {compared} row(s)")

    def _check_datetimes(
        self, sqlite_conn, sample_limit: int, failures: list[str]
    ) -> None:
        self.stdout.write("Datetime samples (UTC instant):")
        for label, field_name in DATETIME_FIELDS:
            model = _model(label)
            field = model._meta.get_field(field_name)
            table = model._meta.db_table
            pk_col = _pk_column(model)
            sql = (
                f'SELECT "{pk_col}", "{field.column}" FROM "{table}" '
                f'WHERE "{field.column}" IS NOT NULL LIMIT {int(sample_limit)}'
            )
            compared = 0
            for row in sqlite_conn.execute(sql):
                pk, raw = row[0], row[1]
                try:
                    obj = _get_pg_object(model, sqlite_conn, pk)
                except model.DoesNotExist:
                    failures.append(
                        f"{label} pk={pk} missing on PostgreSQL (datetime check)"
                    )
                    continue
                pg_value = getattr(obj, field_name)
                try:
                    sqlite_dt = _parse_dt(raw)
                    pg_dt = _parse_dt(pg_value)
                except ValueError as exc:
                    failures.append(
                        f"datetime parse error {label}.{field_name} pk={pk}: {exc}"
                    )
                    continue
                if not _same_utc_instant(sqlite_dt, pg_dt):
                    failures.append(
                        f"datetime mismatch {label}.{field_name} pk={pk}: "
                        f"sqlite={sqlite_dt} postgres={pg_dt}"
                    )
                compared += 1
            self.stdout.write(f"  {label}.{field_name}: {compared} row(s)")

    def _check_media(
        self, warnings: list[str], failures: list[str], *, strict: bool
    ) -> None:
        meeting_model = _model("meetings.Meeting")
        sample_model = _model("diarization.SpeakerAudioSample")
        missing = 0
        checked = 0

        def _note(kind: str, pk, field: str, raw: str) -> None:
            nonlocal missing
            missing += 1
            msg = f"media missing {kind} pk={pk} {field}={raw}"
            if strict:
                failures.append(msg)
            else:
                warnings.append("WARNING: " + msg)

        for meeting in meeting_model.objects.all().only("id", *MEDIA_MEETING_FIELDS):
            for field in MEDIA_MEETING_FIELDS:
                raw = getattr(meeting, field) or ""
                if not str(raw).strip():
                    continue
                checked += 1
                if not _resolve_media_path(str(raw)).is_file():
                    _note("Meeting", meeting.pk, field, raw)

        for sample in sample_model.objects.all().only("id", "audio_path"):
            raw = sample.audio_path or ""
            if not str(raw).strip():
                continue
            checked += 1
            if not _resolve_media_path(str(raw)).is_file():
                _note("SpeakerAudioSample", sample.pk, "audio_path", raw)

        self.stdout.write(f"Media paths checked: {checked}; missing: {missing}")

    def _check_pgvector(self, failures: list[str]) -> None:
        from src.embeddings.cohort import EMBEDDING_VECTOR_DIMENSIONS

        self.stdout.write("pgvector:")
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT extname, extversion FROM pg_extension WHERE extname = %s",
                ["vector"],
            )
            row = cursor.fetchone()
            if row is None:
                failures.append("pgvector extension is not installed")
                self.stdout.write("  extension: MISSING")
                return
            self.stdout.write(f"  extension: {row[0]} {row[1]} [OK]")
            cursor.execute(
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                WHERE c.relname = %s AND a.attname = %s AND NOT a.attisdropped
                """,
                ["entity_summaries", "embedding"],
            )
            col = cursor.fetchone()
            expected = f"vector({EMBEDDING_VECTOR_DIMENSIONS})"
            actual = col[0] if col else None
            mark = "OK" if actual == expected else "MISMATCH"
            self.stdout.write(f"  entity_summaries.embedding: {actual} [{mark}]")
            if actual != expected:
                failures.append(
                    f"entity_summaries.embedding type {actual!r} != {expected!r}"
                )
            cursor.execute(
                """
                SELECT column_name FROM information_schema.columns
                WHERE table_name = %s
                  AND (
                    column_name LIKE %s
                    OR column_name = %s
                  )
                """,
                ["entity_summaries", "embedding_%", "embedded_at"],
            )
            provenance = {item[0] for item in cursor.fetchall()}
            required = {
                "embedding_model_id",
                "embedding_model_revision",
                "embedding_dimensions",
                "embedding_normalization_version",
                "embedding_input_prefix_policy",
                "embedding_max_input_tokens",
                "embedding_truncation_policy",
                "embedding_source_text_hash",
                "embedding_model_input_hash",
                "embedding_input_truncated",
                "embedding_source_token_count",
                "embedding_pipeline_version",
                "embedded_at",
            }
            missing = sorted(required - provenance)
            if missing:
                failures.append(
                    "missing EntitySummary embedding provenance columns: "
                    + ", ".join(missing)
                )
            else:
                self.stdout.write("  provenance columns: OK")
