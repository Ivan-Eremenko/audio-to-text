"""Contract tests for meeting-context types. No Django ORM, no ML runtime."""

from __future__ import annotations

from uuid import uuid4

import pytest
from pydantic import ValidationError

from src.contracts.meeting_context import (
    MEETING_CONTEXT_EMBEDDING_PIPELINE_VERSION,
    MEETING_CONTEXT_PIPELINE_VERSION,
    MEETING_CONTEXT_STUB_MODEL_NAME,
    TERM_MAX_LENGTH,
    MeetingContextChunk,
    MeetingContextDocument,
    MeetingContextReduceDocument,
    hash_context_source_text,
    hash_transcript_input,
    is_gate_eligible,
    materialize_meeting_context_document,
    meeting_context_document_json_schema,
    meeting_context_embedding_source_text,
    sanitize_meeting_context_terms,
)


def _document(**overrides) -> MeetingContextDocument:
    payload = {
        "summary_text": (
            "Команда обсуждает план закупок на квартал. "
            "Данные о поступлениях ведут в отчётность."
        ),
        "purpose": "Сформировать план закупок и источники данных для отчётности.",
        "workstreams": [
            {
                "name": "План закупок",
                "description": "Согласовать номенклатуру и сроки.",
                "source_turn_ids": [str(uuid4())],
            }
        ],
        "decisions_or_outcomes": ["Не включать Excel-выгрузки в отчёт 1С."],
        "central_domain_terms": ["закупки", "отчётность"],
        "incidental_terms": ["Excel"],
        "source_turn_ids": [],
    }
    ws_ids = payload["workstreams"][0]["source_turn_ids"]
    payload["source_turn_ids"] = list(ws_ids)
    payload.update(overrides)
    return MeetingContextDocument.model_validate(payload)


def test_summary_sentence_bounds() -> None:
    with pytest.raises(ValidationError, match="sentences"):
        _document(summary_text="Только одно предложение.")
    with pytest.raises(ValidationError, match="sentences"):
        _document(
            summary_text="Раз. Два. Три. Четыре. Пять."
        )


def test_incidental_and_central_must_be_disjoint() -> None:
    with pytest.raises(ValidationError, match="disjoint"):
        _document(central_domain_terms=["Excel"], incidental_terms=["excel"])


def test_purpose_without_workstreams_is_ok() -> None:
    doc = MeetingContextDocument(
        summary_text="Первая мысль о встрече. Вторая мысль о результате.",
        purpose="Синхронизация статуса проекта.",
        workstreams=[],
        source_turn_ids=[uuid4()],
    )
    assert doc.workstreams == []


def test_empty_purpose_rejected() -> None:
    with pytest.raises(ValidationError):
        MeetingContextDocument.model_validate(
            {
                "summary_text": "Первая мысль о встрече. Вторая мысль о результате.",
                "purpose": "   ",
                "workstreams": [],
                "decisions_or_outcomes": [],
                "central_domain_terms": [],
                "incidental_terms": [],
                "source_turn_ids": [str(uuid4())],
            }
        )


def test_incidental_excel_is_excluded_from_embedding_text() -> None:
    turn_id = uuid4()
    doc = _document(
        purpose="Разработка мультиагентской выгрузки данных.",
        workstreams=[
            {
                "name": "Агентный пайплайн",
                "description": "JSON в dataframe.",
                "source_turn_ids": [str(turn_id)],
            }
        ],
        decisions_or_outcomes=["Выгрузка набора данных готова."],
        central_domain_terms=["агенты", "dataframe"],
        incidental_terms=["Excel"],
        source_turn_ids=[str(turn_id)],
        summary_text=(
            "Команда собирает мультиагентский пайплайн. "
            "Результат выгружается во внешний файл."
        ),
    )
    source = meeting_context_embedding_source_text(
        purpose=doc.purpose,
        workstreams=doc.workstreams,
        decisions_or_outcomes=doc.decisions_or_outcomes,
    )
    assert "Excel" not in source
    assert "агент" in source.casefold() or "пайплайн" in source.casefold()
    digest = hash_context_source_text(
        purpose=doc.purpose,
        workstreams=doc.workstreams,
        decisions_or_outcomes=doc.decisions_or_outcomes,
    )
    assert len(digest) == 64
    again = hash_context_source_text(
        purpose=doc.purpose,
        workstreams=doc.workstreams,
        decisions_or_outcomes=doc.decisions_or_outcomes,
    )
    assert digest == again


def test_transcript_hash_is_stable() -> None:
    turn_id = uuid4()
    speaker = uuid4()
    first = hash_transcript_input([(turn_id, "hello", speaker, 1.0)])
    second = hash_transcript_input([(turn_id, "hello", speaker, 1.0)])
    assert first == second
    changed = hash_transcript_input([(turn_id, "hello!", speaker, 1.0)])
    assert changed != first


def test_gate_eligible_rejects_stub_stale_and_missing_embed() -> None:
    digest = "a" * 64
    kwargs = dict(
        pipeline_version=MEETING_CONTEXT_PIPELINE_VERSION,
        model_name="qwen",
        is_stale=False,
        transcript_input_hash=digest,
        expected_transcript_hash=digest,
        context_source_text_hash=digest,
        expected_context_hash=digest,
        embedding_pipeline_version=MEETING_CONTEXT_EMBEDDING_PIPELINE_VERSION,
        has_embedding=True,
        embedded_at_set=True,
        embedding_source_text_hash=digest,
        embedding_model_input_hash=digest,
    )
    assert is_gate_eligible(**kwargs) is True
    assert is_gate_eligible(**{**kwargs, "model_name": MEETING_CONTEXT_STUB_MODEL_NAME}) is False
    assert is_gate_eligible(**{**kwargs, "is_stale": True}) is False
    assert is_gate_eligible(**{**kwargs, "has_embedding": False}) is False
    assert is_gate_eligible(**{**kwargs, "expected_transcript_hash": "b" * 64}) is False




def test_chunk_unknown_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        MeetingContextChunk.model_validate(
            {"chunk_id": "c0", "extra": True, "source_turn_ids": []}
        )


def test_workstream_and_outcome_bounds() -> None:
    turn_id = str(uuid4())
    too_many = [
        {"name": f"WS{i}", "description": "d", "source_turn_ids": [turn_id]}
        for i in range(9)
    ]
    with pytest.raises(ValidationError):
        _document(workstreams=too_many, source_turn_ids=[turn_id])
    with pytest.raises(ValidationError):
        _document(central_domain_terms=["x" * 121])


def test_sanitize_drops_overlong_terms() -> None:
    kept = "Excel"
    dropped = "x" * (TERM_MAX_LENGTH + 1)
    assert sanitize_meeting_context_terms([kept, dropped, "  "]) == [kept]


def test_reduce_document_drops_overlong_terms() -> None:
    long_term = "x" * (TERM_MAX_LENGTH + 1)
    reduced = MeetingContextReduceDocument.model_validate(
        {
            "summary_text": (
                "Команда обсуждает план закупок на квартал. "
                "Данные о поступлениях ведут в отчётность."
            ),
            "purpose": "Сформировать план закупок.",
            "workstreams": [{"name": "План закупок", "source_chunk_ids": ["c0"]}],
            "central_domain_terms": ["закупки", long_term],
            "incidental_terms": [long_term, "Excel"],
        }
    )
    assert reduced.central_domain_terms == ["закупки"]
    assert reduced.incidental_terms == ["Excel"]


def test_reduce_schema_omits_turn_uuids() -> None:
    schema = meeting_context_document_json_schema()["schema"]
    properties = schema.get("properties") or {}
    assert "source_turn_ids" not in properties
    assert "source_refs" not in properties
    defs = schema.get("$defs") or schema.get("definitions") or {}
    workstream = defs.get("MeetingContextReduceWorkstream") or {}
    ws_props = workstream.get("properties") or {}
    assert "source_chunk_ids" in ws_props
    assert "source_turn_ids" not in ws_props


def _map_chunk(chunk_id: str, turn_id):
    return MeetingContextChunk.model_validate(
        {
            "chunk_id": chunk_id,
            "purpose_fragments": ["план"],
            "workstreams": [
                {
                    "name": "План закупок",
                    "description": "Номенклатура",
                    "source_turn_ids": [str(turn_id)],
                }
            ],
            "source_turn_ids": [str(turn_id)],
        }
    )


def test_materialize_attaches_turn_ids_from_cited_chunks() -> None:
    turn_a = uuid4()
    turn_b = uuid4()
    reduced = MeetingContextReduceDocument.model_validate(
        {
            "summary_text": (
                "Команда обсуждает план закупок на квартал. "
                "Параллельно идёт отдельный поток по отчётности."
            ),
            "purpose": "Сформировать план закупок и отчётность.",
            "workstreams": [
                {"name": "План закупок", "source_chunk_ids": ["c0"]},
                {"name": "Отчётность", "source_chunk_ids": ["c1"]},
            ],
            "incidental_terms": ["Excel"],
        }
    )
    document = materialize_meeting_context_document(
        reduced,
        [_map_chunk("c0", turn_a), _map_chunk("c1", turn_b)],
    )
    assert document.workstreams[0].source_turn_ids == [turn_a]
    assert document.workstreams[1].source_turn_ids == [turn_b]
    assert document.source_turn_ids == [turn_a, turn_b]


def test_materialize_empty_chunk_ids_uses_all_chunks() -> None:
    turn_a = uuid4()
    turn_b = uuid4()
    reduced = MeetingContextReduceDocument.model_validate(
        {
            "summary_text": (
                "Команда обсуждает план закупок на квартал. "
                "Данные о поступлениях ведут в отчётность."
            ),
            "purpose": "Сформировать план закупок.",
            "workstreams": [{"name": "План закупок", "source_chunk_ids": []}],
            "incidental_terms": ["Excel"],
        }
    )
    document = materialize_meeting_context_document(
        reduced,
        [_map_chunk("c0", turn_a), _map_chunk("c1", turn_b)],
    )
    assert document.workstreams[0].source_turn_ids == [turn_a, turn_b]


def test_materialize_unknown_chunk_ids_fail_closed() -> None:
    reduced = MeetingContextReduceDocument.model_validate(
        {
            "summary_text": (
                "Команда обсуждает план закупок на квартал. "
                "Данные о поступлениях ведут в отчётность."
            ),
            "purpose": "Сформировать план закупок.",
            "workstreams": [{"name": "План закупок", "source_chunk_ids": ["c99"]}],
        }
    )
    with pytest.raises(ValueError, match="unknown source_chunk_ids"):
        materialize_meeting_context_document(reduced, [_map_chunk("c0", uuid4())])


def test_embedding_source_hash_matches_prepared_input() -> None:
    from src.embeddings.cohort import load_meeting_context_embedding_cohort
    from src.embeddings.input import WhitespaceTokenizer, prepare_embedding_input

    turn_id = uuid4()
    doc = _document(
        purpose="Разработка мультиагентской выгрузки данных.",
        workstreams=[
            {
                "name": "Агентный пайплайн",
                "description": "JSON в dataframe.",
                "source_turn_ids": [str(turn_id)],
            }
        ],
        decisions_or_outcomes=["Выгрузка набора данных готова."],
        central_domain_terms=["агенты", "dataframe"],
        incidental_terms=["Excel"],
        source_turn_ids=[str(turn_id)],
        summary_text=(
            "Команда собирает мультиагентский пайплайн. "
            "Результат выгружается во внешний файл."
        ),
    )
    source = meeting_context_embedding_source_text(
        purpose=doc.purpose,
        workstreams=[item.model_dump() for item in doc.workstreams],
        decisions_or_outcomes=doc.decisions_or_outcomes,
    )
    digest = hash_context_source_text(
        purpose=doc.purpose,
        workstreams=[item.model_dump() for item in doc.workstreams],
        decisions_or_outcomes=doc.decisions_or_outcomes,
    )
    prepared = prepare_embedding_input(
        source,
        load_meeting_context_embedding_cohort(),
        WhitespaceTokenizer(),
    )
    assert prepared.source_text_hash == digest
    assert "Excel" not in prepared.source_text
