"""Export, validate, apply, and job tests for meeting context."""

from __future__ import annotations

import json
from io import StringIO
from unittest.mock import patch
from uuid import uuid4

import pytest
from django.core.management import call_command
from django.db import IntegrityError, connection, transaction

from apps.analysis.meeting_context_apply import (
    apply_meeting_context,
    current_meeting_summary,
    delete_meeting_context,
)
from apps.analysis.meeting_context_embed import embed_meeting_summary
from apps.analysis.meeting_context_export import export_meeting_context
from apps.analysis.meeting_context_job_runner import process_queued_meeting_context_jobs
from apps.analysis.meeting_context_jobs import (
    MeetingContextEnqueueDisabled,
    create_queued_meeting_context_job_for_meeting,
    maybe_auto_enqueue_meeting_context,
)
from apps.analysis.meeting_context_pipeline import run_meeting_context
from apps.analysis.meeting_context_read import (
    accessible_meeting_summaries,
    project_meeting_context_coverage,
)
from apps.analysis.meeting_context_validate import (
    validate_meeting_context_chunk,
    validate_meeting_context_document,
)
from apps.analysis.models import (
    EntityCategory,
    EntityDictionary,
    EntitySummary,
    MeetingSummary,
    MeetingSummaryRunJob,
)
from apps.analysis.services import generate_summaries_for_meeting, get_or_create_analysis_state
from apps.diarization.models import SpeakerTurn
from apps.meetings.models import Meeting, MeetingSpeaker
from apps.projects.models import Project
from src.contracts.meeting_context import (
    MEETING_CONTEXT_PIPELINE_VERSION,
    MeetingContextChunk,
    MeetingContextDocument,
    MeetingContextTurn,
    meeting_context_embedding_source_text,
)
from src.embeddings.cohort import EMBEDDING_VECTOR_DIMENSIONS
from src.llm.providers.base import CompletionResult
from tests.test_permission_matrix import build_permission_matrix_fixture


def _meeting_with_turns(*, title: str = "CTX", texts: list[str] | None = None) -> Meeting:
    project = Project.objects.create(name=f"P {title}")
    meeting = Meeting.objects.create(project=project, title=title, sample_id=title)
    speaker = MeetingSpeaker.objects.create(meeting=meeting, local_label="S1")
    for index, text in enumerate(texts or ["Обсуждаем план закупок и Excel как источник."]):
        SpeakerTurn.objects.create(
            meeting=meeting,
            meeting_speaker=speaker,
            source_turn_id=f"t{index}",
            start_s=float(index),
            end_s=float(index) + 1.0,
            text=text,
        )
    return meeting


def _document_for_export(export, *, incidental: str = "Excel") -> MeetingContextDocument:
    turn_ids = [str(turn.turn_id) for turn in export.turns]
    return MeetingContextDocument.model_validate(
        {
            "summary_text": (
                "Встреча посвящена плану закупок. "
                "Отчётность не будет включать выгрузки из таблиц."
            ),
            "purpose": "Сформировать план закупок.",
            "workstreams": [
                {
                    "name": "План закупок",
                    "description": "Номенклатура и сроки.",
                    "source_turn_ids": turn_ids[:1],
                }
            ],
            "decisions_or_outcomes": ["Не тянуть таблицу в 1С."],
            "central_domain_terms": ["закупки"],
            "incidental_terms": [incidental],
            "source_turn_ids": turn_ids,
        }
    )


class _ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.requests: list[dict] = []

    def complete_chat(self, **kwargs) -> CompletionResult:
        self.requests.append(kwargs)
        content = self._responses[len(self.requests) - 1]
        return CompletionResult(content=content, model="fake", latency_sec=0.01)


def _chunk_json(chunk_id: str, turn_ids: list[str]) -> str:
    return json.dumps(
        {
            "chunk_id": chunk_id,
            "purpose_fragments": ["план закупок"],
            "workstreams": [
                {
                    "name": "План закупок",
                    "description": "Номенклатура",
                    "source_turn_ids": turn_ids,
                }
            ],
            "decisions_or_outcomes": [],
            "central_domain_terms": ["закупки"],
            "incidental_terms": ["Excel"],
            "source_turn_ids": turn_ids,
        }
    )


def _document_json(*, chunk_ids: list[str] | None = None) -> str:
    return json.dumps(
        {
            "summary_text": (
                "Встреча посвящена плану закупок. "
                "Таблицы упоминаются только как источник чисел."
            ),
            "purpose": "Сформировать план закупок.",
            "workstreams": [
                {
                    "name": "План закупок",
                    "description": "Номенклатура и сроки.",
                    "source_chunk_ids": list(chunk_ids or ["c0"]),
                }
            ],
            "decisions_or_outcomes": ["Не включать таблицу в 1С."],
            "central_domain_terms": ["закупки"],
            "incidental_terms": ["Excel"],
        }
    )


@pytest.mark.django_db
def test_export_empty_transcript_has_no_turns() -> None:
    project = Project.objects.create(name="Empty")
    meeting = Meeting.objects.create(project=project, title="Empty", sample_id="e")
    export = export_meeting_context(meeting)
    assert export.turns == []
    assert export.chunks == []


@pytest.mark.django_db
def test_export_chunks_by_turns_and_hash_stability() -> None:
    texts = [f"turn {i} " + ("x" * 20) for i in range(5)]
    meeting = _meeting_with_turns(title="chunked", texts=texts)
    export = export_meeting_context(meeting, max_turns=2, max_chars=10_000)
    assert len(export.turns) == 5
    assert len(export.chunks) == 3
    again = export_meeting_context(meeting, max_turns=2, max_chars=10_000)
    assert export.transcript_input_hash == again.transcript_input_hash


@pytest.mark.django_db
def test_validate_rejects_unknown_turn_ids() -> None:
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    bogus = uuid4()
    chunk = MeetingContextChunk.model_validate(
        {
            "chunk_id": "c0",
            "purpose_fragments": ["x"],
            "workstreams": [],
            "source_turn_ids": [str(bogus)],
        }
    )
    _validated, issues = validate_meeting_context_chunk(
        chunk_id="c0",
        request_turns=export.chunks[0],
        response=chunk,
    )
    assert any(issue.code == "unknown_turn_id" for issue in issues)


@pytest.mark.django_db
def test_validate_document_unknown_ids_fail_closed() -> None:
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    turn_ids = [turn.turn_id for turn in export.turns]
    mapped = MeetingContextChunk(
        chunk_id="c0",
        purpose_fragments=["план"],
        workstreams=[],
        source_turn_ids=turn_ids,
    )
    doc = _document_for_export(export)
    doc = doc.model_copy(update={"source_turn_ids": [uuid4()]})
    result = validate_meeting_context_document(
        chunks=[mapped],
        response=doc,
        allowed_turn_ids=set(export.allowed_turn_ids),
        excerpt_by_id={turn.turn_id: turn.text for turn in export.turns},
    )
    assert result.ok is False
    assert any(issue.code == "unknown_turn_id" for issue in result.issues)


def test_validate_chunk_stamps_turn_ids_when_llm_omits_them() -> None:
    turn_id = uuid4()
    turns = [MeetingContextTurn(turn_id=turn_id, text="план закупок на квартал")]
    chunk = MeetingContextChunk.model_validate(
        {
            "chunk_id": "c0",
            "purpose_fragments": ["план"],
            "workstreams": [{"name": "Закупки", "description": "номенклатура"}],
        }
    )
    validated, issues = validate_meeting_context_chunk(
        chunk_id="c0",
        request_turns=turns,
        response=chunk,
    )
    assert issues == []
    assert validated is not None
    assert validated.source_turn_ids == [turn_id]
    assert validated.workstreams[0].source_turn_ids == [turn_id]


def test_validate_document_recovers_source_turns_when_reduce_left_them_empty() -> None:
    turn_id = uuid4()
    mapped = MeetingContextChunk.model_validate(
        {
            "chunk_id": "c0",
            "purpose_fragments": ["план"],
            "workstreams": [{"name": "Закупки"}],
        }
    )
    doc = MeetingContextDocument.model_validate(
        {
            "summary_text": (
                "Команда обсуждает план закупок на квартал. "
                "Таблицы упоминаются только как источник чисел."
            ),
            "purpose": "Сформировать план закупок.",
            "workstreams": [{"name": "План закупок", "description": "Номенклатура."}],
            "source_turn_ids": [],
        }
    )
    result = validate_meeting_context_document(
        chunks=[mapped],
        response=doc,
        allowed_turn_ids={turn_id},
        excerpt_by_id={turn_id: "план закупок"},
    )
    assert result.ok is True
    assert result.document is not None
    assert result.document.source_turn_ids == [turn_id]
    assert result.document.workstreams[0].source_turn_ids == [turn_id]


@pytest.mark.django_db
def test_apply_does_not_touch_entity_summary_and_skips_stub_overwrite() -> None:
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    assert EntitySummary.objects.filter(meeting=meeting).count() == 0
    doc = _document_for_export(export)
    apply_meeting_context(
        meeting,
        doc,
        transcript_input_hash=export.transcript_input_hash,
        model_id="llm-model",
    )
    assert EntitySummary.objects.filter(meeting=meeting).count() == 0
    row = MeetingSummary.objects.get(meeting=meeting)
    assert row.model_name == "llm-model"
    assert row.pipeline_version == MEETING_CONTEXT_PIPELINE_VERSION
    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {}), "analytics_status": "entity_summaries_generated"}
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])
    apply_meeting_context(
        meeting,
        doc,
        transcript_input_hash=export.transcript_input_hash,
        model_id="llm-model",
    )
    state.refresh_from_db()
    assert state.metadata.get("analytics_status") == "entity_summaries_generated"
    assert state.metadata.get("meeting_context_status") == "hash_skip"
    generate_summaries_for_meeting(meeting)
    row.refresh_from_db()
    assert row.model_name == "llm-model"
    assert row.purpose == doc.purpose
    source = meeting_context_embedding_source_text(
        purpose=row.purpose,
        workstreams=row.workstreams,
        decisions_or_outcomes=row.decisions_or_outcomes,
    )
    assert "Excel" not in source


@pytest.mark.django_db
def test_stub_creates_meeting_summary_only_when_missing() -> None:
    meeting = _meeting_with_turns()
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 0
    generate_summaries_for_meeting(meeting)
    row = MeetingSummary.objects.get(meeting=meeting)
    assert row.model_name == "deterministic-w4-mvp"
    generate_summaries_for_meeting(meeting)
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 1


@pytest.mark.django_db
def test_unique_meeting_constraint() -> None:
    meeting = _meeting_with_turns()
    MeetingSummary.objects.create(meeting=meeting, summary_text="one", model_name="a")
    with pytest.raises(IntegrityError):
        with transaction.atomic():
            MeetingSummary.objects.create(meeting=meeting, summary_text="two", model_name="b")


@pytest.mark.django_db
def test_embedding_field_dimensions_match_cohort() -> None:
    field = MeetingSummary._meta.get_field("embedding")
    assert field.dimensions == EMBEDDING_VECTOR_DIMENSIONS


@pytest.mark.django_db
def test_apply_hash_skip_and_stale_reason(monkeypatch) -> None:
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    doc = _document_for_export(export)
    apply_meeting_context(
        meeting,
        doc,
        transcript_input_hash=export.transcript_input_hash,
        model_id="llm-model",
    )
    again = apply_meeting_context(
        meeting,
        doc,
        transcript_input_hash=export.transcript_input_hash,
        model_id="llm-model",
    )
    assert again.skipped is True

    changed = doc.model_copy(update={"purpose": "Другая цель встречи про отчётность."})
    updated = apply_meeting_context(
        meeting,
        changed,
        transcript_input_hash=export.transcript_input_hash,
        model_id="llm-model",
    )
    assert updated.updated is True
    row = current_meeting_summary(meeting)
    assert row is not None
    assert row.embedded_at is None
    assert row.embedding is None


@pytest.mark.django_db
def test_embed_fail_closed_on_sqlite() -> None:
    if connection.vendor == "postgresql":
        pytest.skip("sqlite fail-closed is the non-pgvector path")
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    apply_meeting_context(
        meeting,
        _document_for_export(export),
        transcript_input_hash=export.transcript_input_hash,
        model_id="llm-model",
    )
    row = current_meeting_summary(meeting)
    from src.embeddings.fake import FakeEmbeddingProvider
    from src.embeddings.cohort import load_meeting_context_embedding_cohort
    from apps.analysis.entity_embedding_pipeline import EmbeddingBackendError

    with pytest.raises(EmbeddingBackendError):
        embed_meeting_summary(
            row,
            provider=FakeEmbeddingProvider(),
            cohort=load_meeting_context_embedding_cohort(),
        )


@pytest.mark.django_db
def test_pipeline_empty_transcript_fails_without_apply() -> None:
    project = Project.objects.create(name="NoTurns")
    meeting = Meeting.objects.create(project=project, title="NoTurns", sample_id="nt")
    result = run_meeting_context(meeting, apply=True)
    assert result.ok is False
    assert result.stage == "export"
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_pipeline_map_reduce_dry_run() -> None:
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    turn_ids = [str(turn.turn_id) for turn in export.turns]
    provider = _ScriptedLLM(
        [_chunk_json("c0", turn_ids), _document_json()]
    )
    result = run_meeting_context(
        meeting,
        apply=False,
        provider=provider,
        model="fake",
    )
    assert result.ok is True
    assert result.dry_run is True
    assert result.document is not None
    assert "Excel" in result.document.incidental_terms
    assert result.document.workstreams[0].source_turn_ids
    assert str(result.document.workstreams[0].source_turn_ids[0]) in turn_ids
    reduce_prompt = provider.requests[1]["messages"][1].content
    payload_json = reduce_prompt[reduce_prompt.index("{") :]
    assert '"source_turn_ids"' not in payload_json
    for turn_id in turn_ids:
        assert turn_id not in payload_json
    source = meeting_context_embedding_source_text(
        purpose=result.document.purpose,
        workstreams=result.document.workstreams,
        decisions_or_outcomes=result.document.decisions_or_outcomes,
    )
    assert "Excel" not in source
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 0
    assert len(provider.requests) == 2


@pytest.mark.django_db
def test_jobs_reuse_active_kill_switch_and_runner(settings) -> None:
    meeting = _meeting_with_turns()
    first, created = create_queued_meeting_context_job_for_meeting(meeting)
    assert created is True
    second, created_again = create_queued_meeting_context_job_for_meeting(meeting)
    assert created_again is False
    assert second.id == first.id

    other = _meeting_with_turns(title="blocked")
    settings.MEETING_CONTEXT_DISABLED_PROJECT_IDS = [str(other.project_id)]
    with pytest.raises(MeetingContextEnqueueDisabled):
        create_queued_meeting_context_job_for_meeting(other)

    fake = type(
        "R",
        (),
        {
            "ok": True,
            "dry_run": False,
            "turn_count": 1,
            "chunk_count": 1,
            "model_id": "fake",
            "error": "",
            "issues": [],
            "hash_skip": False,
            "embed_only": False,
            "embedded": True,
            "stage": "embed",
            "duration_sec": 0.1,
            "duration_label": "0s",
            "apply": None,
            "document": None,
        },
    )()
    with patch(
        "apps.analysis.meeting_context_job_runner.run_meeting_context",
        return_value=fake,
    ):
        batch = process_queued_meeting_context_jobs(limit=1, meeting=meeting)
    assert batch.succeeded == 1
    first.refresh_from_db()
    assert first.status == MeetingSummaryRunJob.Status.SUCCEEDED


@pytest.mark.django_db
def test_auto_enqueue_respects_flag_and_turns(settings) -> None:
    meeting = _meeting_with_turns()
    settings.MEETING_CONTEXT_AUTO_ENQUEUE = False
    maybe_auto_enqueue_meeting_context(meeting, reason="asr_succeeded")
    assert MeetingSummaryRunJob.objects.count() == 0
    settings.MEETING_CONTEXT_AUTO_ENQUEUE = True
    maybe_auto_enqueue_meeting_context(meeting, reason="asr_succeeded")
    assert MeetingSummaryRunJob.objects.filter(meeting=meeting).count() == 1
    empty_project = Project.objects.create(name="No")
    empty = Meeting.objects.create(project=empty_project, title="No", sample_id="no")
    maybe_auto_enqueue_meeting_context(empty, reason="transcript_import")
    assert MeetingSummaryRunJob.objects.filter(meeting=empty).count() == 0


@pytest.mark.django_db
def test_coverage_mixed_and_permissions() -> None:
    fixture = build_permission_matrix_fixture()
    meeting_a = fixture.meetings["a"]
    meeting_b = fixture.meetings["b"]
    export = export_meeting_context(meeting_a)
    apply_meeting_context(
        meeting_a,
        _document_for_export(export),
        transcript_input_hash=export.transcript_input_hash,
        model_id="llm-model",
    )
    generate_summaries_for_meeting(meeting_b)
    counts = project_meeting_context_coverage(fixture.project, user=fixture.users["pm"])
    assert counts["gate_enabled"] is False
    assert counts["mode"] == "shadow"
    assert counts["promotion_status"] == "uncalibrated"
    assert counts["coverage_gate"]["passed"] is False
    assert "eligible_ratio" in counts["coverage_gate"]["blockers"] or counts["eligible"] < 2
    assert counts["unembedded"] == 1
    assert counts["stub_only"] == 1
    assert counts["total_meetings"] == 2
    assert accessible_meeting_summaries(fixture.users["pm"], fixture.project).count() == 2
    hidden = project_meeting_context_coverage(fixture.project, user=fixture.users["outsider"])
    assert hidden["total_meetings"] == 0
    assert accessible_meeting_summaries(fixture.users["outsider"], fixture.project).count() == 0


@pytest.mark.django_db
def test_run_meeting_context_jobs_command() -> None:
    meeting = _meeting_with_turns(title="cli")
    create_queued_meeting_context_job_for_meeting(meeting, requested_by=None)
    fake = type(
        "R",
        (),
        {
            "ok": True,
            "dry_run": False,
            "turn_count": 1,
            "chunk_count": 1,
            "model_id": "fake",
            "error": "",
            "issues": [],
            "hash_skip": True,
            "embed_only": True,
            "embedded": True,
            "stage": "embed",
            "duration_sec": 0.01,
            "duration_label": "0s",
            "apply": None,
            "document": None,
        },
    )()
    stdout = StringIO()
    with patch(
        "apps.analysis.meeting_context_job_runner.run_meeting_context",
        return_value=fake,
    ):
        call_command("run_meeting_context_jobs", "--once", stdout=stdout)
    assert "succeeded=1" in stdout.getvalue()


@pytest.mark.django_db
def test_validate_empty_chunk_theme() -> None:
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    chunk = MeetingContextChunk.model_validate(
        {
            "chunk_id": "c0",
            "purpose_fragments": [],
            "workstreams": [],
            "source_turn_ids": [str(export.turns[0].turn_id)],
        }
    )
    _validated, issues = validate_meeting_context_chunk(
        chunk_id="c0",
        request_turns=export.chunks[0],
        response=chunk,
    )
    assert any(issue.code == "empty_chunk_theme" for issue in issues)












@pytest.mark.django_db
def test_pipeline_does_not_hash_skip_when_requested_model_differs(monkeypatch) -> None:
    from apps.analysis.meeting_context_embed import MeetingContextEmbedResult

    monkeypatch.setattr(
        "apps.analysis.meeting_context_pipeline.embed_meeting_summary",
        lambda *_args, **_kwargs: MeetingContextEmbedResult(embedded=True),
    )
    meeting = _meeting_with_turns(title="model-rerun")
    export = export_meeting_context(meeting)
    turn_ids = [str(turn.turn_id) for turn in export.turns]
    first = _ScriptedLLM([_chunk_json("c0", turn_ids), _document_json()])
    created = run_meeting_context(meeting, apply=True, provider=first, model="qwen-a")
    assert created.hash_skip is False
    row = MeetingSummary.objects.get(meeting=meeting)
    assert row.model_name == "qwen-a"

    rerun = _ScriptedLLM([_chunk_json("c0", turn_ids), _document_json()])
    result = run_meeting_context(meeting, apply=True, provider=rerun, model="qwen-b")
    assert result.hash_skip is False
    assert result.embed_only is False
    assert len(rerun.requests) == 2
    row.refresh_from_db()
    assert row.model_name == "qwen-b"


@pytest.mark.django_db
def test_pipeline_embed_only_retry_skips_llm_on_sqlite() -> None:
    if connection.vendor == "postgresql":
        pytest.skip("embed-only sqlite fail path")
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    turn_ids = [str(turn.turn_id) for turn in export.turns]
    first = _ScriptedLLM([_chunk_json("c0", turn_ids), _document_json()])
    result = run_meeting_context(meeting, apply=True, provider=first, model="fake")
    assert result.ok is False
    assert result.stage == "embed"
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 1
    second = _ScriptedLLM([])
    retry = run_meeting_context(meeting, apply=True, provider=second, model="fake")
    assert retry.hash_skip is True
    assert retry.embed_only is True
    assert retry.ok is False
    assert retry.stage == "embed"
    assert second.requests == []


@pytest.mark.django_db
def test_job_embed_failure_keeps_summary_and_checkpoints() -> None:
    if connection.vendor == "postgresql":
        pytest.skip("job embed failure is asserted on sqlite")
    meeting = _meeting_with_turns()
    export = export_meeting_context(meeting)
    turn_ids = [str(turn.turn_id) for turn in export.turns]
    job, _ = create_queued_meeting_context_job_for_meeting(meeting)
    provider = _ScriptedLLM([_chunk_json("c0", turn_ids), _document_json()])
    batch = process_queued_meeting_context_jobs(
        limit=1, meeting=meeting, provider=provider
    )
    assert batch.failed == 1
    job.refresh_from_db()
    assert job.status == MeetingSummaryRunJob.Status.FAILED
    assert (job.metadata or {}).get("stage") == "embed"
    assert MeetingSummary.objects.filter(meeting=meeting).exists()
    retry_job, created = create_queued_meeting_context_job_for_meeting(meeting)
    assert created is True
    silent = _ScriptedLLM([])
    again = process_queued_meeting_context_jobs(
        limit=1, meeting=meeting, provider=silent
    )
    assert again.failed == 1
    retry_job.refresh_from_db()
    assert (retry_job.metadata or {}).get("hash_skip") is True
    assert silent.requests == []


@pytest.mark.django_db
def test_asr_success_auto_enqueues_meeting_context() -> None:
    from apps.meetings.asr_executor import AsrExecutorMetadata, AsrExecutorResult
    from apps.meetings.asr_job_runner import claim_queued_job, execute_claimed_asr_job
    from apps.meetings.asr_jobs import create_queued_asr_job_for_meeting
    from apps.meetings.importers import TranscriptImportResult

    meeting = _meeting_with_turns(title="asr-ctx")
    job, _ = create_queued_asr_job_for_meeting(meeting)
    claimed = claim_queued_job(job)

    def _executor(bound_meeting, **_kwargs):
        return AsrExecutorResult(
            meeting_id=str(bound_meeting.id),
            import_result=TranscriptImportResult(
                meeting=bound_meeting,
                project=bound_meeting.project,
                created=False,
                segments_created=1,
                turns_created=1,
                speakers_created=0,
                diarization_run=None,
            ),
            metadata=AsrExecutorMetadata(
                audio_file_path="",
                transcript_json_path="",
                asr_model="mock",
                duration_s=1.0,
                transcription_time_s=0.1,
                rtf=0.1,
                enable_diarization=True,
                diarization_status="ok",
                diarization_mode=None,
                diarization_run_id=None,
                force=False,
            ),
        )

    ok, claimed = execute_claimed_asr_job(claimed, executor=_executor)
    assert ok is True
    assert MeetingSummaryRunJob.objects.filter(meeting=meeting).count() == 1


@pytest.mark.django_db
def test_generate_meeting_contexts_command_dry_run() -> None:
    meeting = _meeting_with_turns(title="cli-gen")
    fake = type(
        "R",
        (),
        {
            "ok": True,
            "dry_run": True,
            "turn_count": 1,
            "chunk_count": 1,
            "model_id": "fake",
            "error": "",
            "issues": [],
            "hash_skip": False,
            "embed_only": False,
            "embedded": False,
            "stage": "apply",
            "duration_sec": 0.01,
            "duration_label": "0s",
            "apply": None,
            "document": None,
        },
    )()
    stdout = StringIO()
    with patch(
        "apps.analysis.management.commands.generate_meeting_contexts.run_meeting_context",
        return_value=fake,
    ):
        call_command(
            "generate_meeting_contexts",
            "--meeting",
            str(meeting.id),
            "--dry-run",
            stdout=stdout,
        )
    assert "[dry-run] ok" in stdout.getvalue()
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 0


@pytest.mark.django_db
def test_delete_meeting_context_removes_row() -> None:
    meeting = _meeting_with_turns(title="left-del")
    export = export_meeting_context(meeting)
    apply_meeting_context(
        meeting,
        _document_for_export(export),
        transcript_input_hash=export.transcript_input_hash,
        model_id="llm-model",
    )
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 1
    result = delete_meeting_context(meeting)
    assert result.deleted is True
    assert MeetingSummary.objects.filter(meeting=meeting).count() == 0
    again = delete_meeting_context(meeting)
    assert again.deleted is False
