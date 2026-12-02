"""Upsert the single MeetingSummary row for a meeting (ADR-009 context path)."""

from __future__ import annotations

from dataclasses import dataclass

from django.db import transaction
from django.utils import timezone

from apps.analysis.models import MeetingSummary
from apps.analysis.services import get_or_create_analysis_state
from src.contracts.meeting_context import (
    MEETING_CONTEXT_PIPELINE_VERSION,
    MEETING_CONTEXT_PROMPT_VERSION,
    MEETING_CONTEXT_STUB_MODEL_NAME,
    MeetingContextDocument,
    hash_context_source_text,
    is_gate_eligible,
    meeting_context_embedding_source_text,
)

EMBEDDING_PROVENANCE_FIELDS = (
    "embedding",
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
)


@dataclass
class ApplyMeetingContextResult:
    created: bool = False
    updated: bool = False
    skipped: bool = False
    marked_stale: int = 0
    dry_run: bool = False
    context_source_text_hash: str = ""
    transcript_input_hash: str = ""


def clear_embedding_provenance(row: MeetingSummary) -> None:
    row.embedding = None
    row.embedding_model_id = ""
    row.embedding_model_revision = ""
    row.embedding_dimensions = None
    row.embedding_normalization_version = ""
    row.embedding_input_prefix_policy = ""
    row.embedding_max_input_tokens = None
    row.embedding_truncation_policy = ""
    row.embedding_source_text_hash = ""
    row.embedding_model_input_hash = ""
    row.embedding_input_truncated = None
    row.embedding_source_token_count = None
    row.embedding_pipeline_version = ""
    row.embedded_at = None


def _row_was_gate_eligible_shape(row: MeetingSummary | None) -> bool:
    if row is None:
        return False
    return (
        (row.pipeline_version or "").strip() == MEETING_CONTEXT_PIPELINE_VERSION
        and (row.model_name or "").strip() not in {"", MEETING_CONTEXT_STUB_MODEL_NAME}
        and not row.is_stale
    )


def current_meeting_summary(meeting) -> MeetingSummary | None:
    return MeetingSummary.objects.filter(meeting=meeting).first()


@dataclass
class DeleteMeetingContextResult:
    deleted: bool = False
    marked_stale: int = 0


def delete_meeting_context(meeting) -> DeleteMeetingContextResult:
    """
    Remove the current MeetingSummary row.
    """
    result = DeleteMeetingContextResult()
    with transaction.atomic():
        row = (
            MeetingSummary.objects.select_for_update()
            .filter(meeting=meeting)
            .first()
        )
        if row is None:
            return result

        model_id = row.model_name or ""
        transcript_input_hash = row.transcript_input_hash or ""
        context_source_text_hash = row.context_source_text_hash or ""
        row.delete()
        result.deleted = True

        _write_audit(
            meeting,
            status="deleted",
            model_id=model_id,
            transcript_input_hash=transcript_input_hash,
            context_source_text_hash=context_source_text_hash,
        )
    return result


def hashes_match_current(
    row: MeetingSummary | None,
    *,
    transcript_input_hash: str,
    pipeline_version: str = MEETING_CONTEXT_PIPELINE_VERSION,
    model_id: str | None = None,
) -> bool:
    if row is None:
        return False
    if (row.transcript_input_hash or "") != transcript_input_hash:
        return False
    if (row.pipeline_version or "") != pipeline_version:
        return False
    stored_model = (row.model_name or "").strip()
    if stored_model in {"", MEETING_CONTEXT_STUB_MODEL_NAME}:
        return False
    requested = (model_id or "").strip()
    if requested and stored_model != requested:
        return False
    return not row.is_stale


def apply_meeting_context(
    meeting,
    document: MeetingContextDocument,
    *,
    transcript_input_hash: str,
    model_id: str,
    dry_run: bool = False,
    prompt_version: str = MEETING_CONTEXT_PROMPT_VERSION,
    pipeline_version: str = MEETING_CONTEXT_PIPELINE_VERSION,
) -> ApplyMeetingContextResult:
    """
    Replace the single MeetingSummary row. Does not touch EntitySummary.
    Contradiction re-retrieval is not enqueued here. Apply only marks
    previously gate-eligible pairs stale when the context text changes.
    Follow-up enqueue happens after a successful embedding in the pipeline.
    """
    workstreams = [item.model_dump(mode="json") for item in document.workstreams]
    context_hash = hash_context_source_text(
        purpose=document.purpose,
        workstreams=workstreams,
        decisions_or_outcomes=document.decisions_or_outcomes,
    )
    result = ApplyMeetingContextResult(
        dry_run=dry_run,
        context_source_text_hash=context_hash,
        transcript_input_hash=transcript_input_hash,
    )
    if dry_run:
        return result

    source_text = meeting_context_embedding_source_text(
        purpose=document.purpose,
        workstreams=workstreams,
        decisions_or_outcomes=document.decisions_or_outcomes,
    )
    now = timezone.now()
    source_refs = [ref.model_dump(mode="json") for ref in document.source_refs]

    with transaction.atomic():
        existing = (
            MeetingSummary.objects.select_for_update()
            .filter(meeting=meeting)
            .first()
        )
        same_content = (
            existing is not None
            and (existing.transcript_input_hash or "") == transcript_input_hash
            and (existing.pipeline_version or "") == pipeline_version
            and (existing.context_source_text_hash or "") == context_hash
            and (existing.model_name or "") == model_id
            and not existing.is_stale
        )
        if same_content:
            result.skipped = True
            _write_audit(
                meeting,
                status="hash_skip",
                model_id=model_id,
                transcript_input_hash=transcript_input_hash,
                context_source_text_hash=context_hash,
            )
            return result

        if existing is None:
            row = MeetingSummary(meeting=meeting)
            result.created = True
        else:
            row = existing
            result.updated = True

        row.summary_text = document.summary_text
        row.purpose = document.purpose
        row.workstreams = workstreams
        row.decisions_or_outcomes = list(document.decisions_or_outcomes)
        row.central_domain_terms = list(document.central_domain_terms)
        row.incidental_terms = list(document.incidental_terms)
        row.source_refs = source_refs
        row.model_name = model_id
        row.prompt_version = prompt_version
        row.pipeline_version = pipeline_version
        row.prompt_metadata = {
            "source": "meeting_context_llm",
            "embedding_source_preview": source_text[:240],
        }
        row.transcript_input_hash = transcript_input_hash
        row.context_source_text_hash = context_hash
        row.generated_at = now
        row.is_stale = False
        row.stale_at = None
        clear_embedding_provenance(row)
        row.save()

        _write_audit(
            meeting,
            status="applied",
            model_id=model_id,
            transcript_input_hash=transcript_input_hash,
            context_source_text_hash=context_hash,
        )

    return result


def _write_audit(
    meeting,
    *,
    status: str,
    model_id: str,
    transcript_input_hash: str,
    context_source_text_hash: str,
    extra: dict | None = None,
) -> None:
    state = get_or_create_analysis_state(meeting)
    metadata = {**(state.metadata or {})}
    blob = {
        "status": status,
        "model_id": model_id,
        "transcript_input_hash": transcript_input_hash,
        "context_source_text_hash": context_source_text_hash,
        "pipeline_version": MEETING_CONTEXT_PIPELINE_VERSION,
        **(extra or {}),
    }
    metadata["meeting_context"] = {
        **(metadata.get("meeting_context") or {}),
        **blob,
    }
    metadata["meeting_context_status"] = status
    state.metadata = metadata
    state.save(update_fields=["metadata", "updated_at"])


def _expected_context_hash(row: MeetingSummary) -> str | None:
    try:
        return hash_context_source_text(
            purpose=row.purpose or "",
            workstreams=row.workstreams or [],
            decisions_or_outcomes=row.decisions_or_outcomes or [],
        )
    except ValueError:
        return None


def meeting_summary_gate_fields(row: MeetingSummary, *, expected_transcript_hash: str) -> dict:
    expected_context = _expected_context_hash(row) or ""
    return {
        "pipeline_version": row.pipeline_version or "",
        "model_name": row.model_name or "",
        "is_stale": bool(row.is_stale),
        "transcript_input_hash": row.transcript_input_hash or "",
        "expected_transcript_hash": expected_transcript_hash,
        "context_source_text_hash": row.context_source_text_hash or "",
        "expected_context_hash": expected_context,
        "embedding_pipeline_version": row.embedding_pipeline_version or "",
        "has_embedding": row.embedding is not None,
        "embedded_at_set": row.embedded_at is not None,
        "embedding_source_text_hash": row.embedding_source_text_hash or "",
        "embedding_model_input_hash": row.embedding_model_input_hash or "",
    }


def row_is_gate_eligible(row: MeetingSummary, *, expected_transcript_hash: str) -> bool:
    expected_context = _expected_context_hash(row)
    if not expected_context:
        return False
    return is_gate_eligible(
        pipeline_version=row.pipeline_version or "",
        model_name=row.model_name or "",
        is_stale=bool(row.is_stale),
        transcript_input_hash=row.transcript_input_hash or "",
        expected_transcript_hash=expected_transcript_hash,
        context_source_text_hash=row.context_source_text_hash or "",
        expected_context_hash=expected_context,
        embedding_pipeline_version=row.embedding_pipeline_version or "",
        has_embedding=row.embedding is not None,
        embedded_at_set=row.embedded_at is not None,
        embedding_source_text_hash=row.embedding_source_text_hash or "",
        embedding_model_input_hash=row.embedding_model_input_hash or "",
    )
