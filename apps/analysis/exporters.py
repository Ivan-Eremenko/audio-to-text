import csv
import json
from io import StringIO

from django.db.models import Q

from apps.analysis.models import EntityMention
from apps.meetings.utils import normalize_sample_id


EXPORT_SCOPES = {"all", "approved", "gold_only", "non_rejected"}
EXPORT_FORMATS = {"jsonl", "csv"}


def build_entity_export_queryset(*, meeting=None, meeting_ids=None, samples=None, scope="non_rejected"):
    if scope not in EXPORT_SCOPES:
        raise ValueError(f"Unsupported export scope: {scope}")

    query = EntityMention.objects.all()
    if meeting is not None:
        query = query.filter(meeting=meeting)
    if meeting_ids:
        query = query.filter(meeting_id__in=meeting_ids)

    if samples:
        meeting_filter = Q()
        for sample in samples:
            canonical_sample = normalize_sample_id(sample)
            meeting_filter |= (
                Q(meeting__sample_id=canonical_sample)
                | Q(meeting__title__icontains=sample)
                | Q(meeting__transcript_json_path__icontains=sample)
            )
        query = query.filter(meeting_filter)

    if scope == "gold_only":
        query = query.filter(is_gold=True)
    elif scope == "approved":
        query = query.filter(
            adjudication_status=EntityMention.AdjudicationStatus.APPROVED
        )
    elif scope == "non_rejected":
        query = query.exclude(
            adjudication_status=EntityMention.AdjudicationStatus.REJECTED
        )

    return query.select_related("meeting", "speaker_turn", "entity").order_by(
        "meeting__title",
        "speaker_turn__start_s",
        "start_s",
        "created_at",
    )


def entity_export_rows(mentions):
    for mention in mentions:
        sample_id = mention.meeting.sample_id
        if not sample_id:
            sample_id = (
                mention.meeting.transcript_json_path.split("/")[-1].replace(".json", "")
                if mention.meeting.transcript_json_path
                else mention.meeting.title
            )

        row = {
            "sample_id": sample_id,
            "turn_id": mention.speaker_turn.source_turn_id
            if mention.speaker_turn
            else None,
            "mention_text": mention.mention_text,
            "normalized_name": mention.normalized_text,
            "category": mention.category,
            "start_time": mention.start_s,
            "end_time": mention.end_s,
            "confidence": float(mention.confidence)
            if mention.confidence is not None
            else None,
            "is_gold": mention.is_gold,
            "adjudication_status": mention.adjudication_status,
            "annotation_source": mention.annotation_source,
            "pipeline_version": mention.pipeline_version,
            "model_id": mention.model_id,
            "canonical_name": mention.entity.canonical_name if mention.entity else "",
            "mention_variants": mention.entity.aliases if mention.entity else [],
        }
        yield row


def render_entity_export(rows, export_format):
    if export_format not in EXPORT_FORMATS:
        raise ValueError(f"Unsupported export format: {export_format}")

    rows = list(rows)
    if export_format == "jsonl":
        return "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in rows
        )

    buffer = StringIO()
    fieldnames = [
        "sample_id",
        "turn_id",
        "mention_text",
        "normalized_name",
        "category",
        "start_time",
        "end_time",
        "confidence",
        "is_gold",
        "adjudication_status",
        "annotation_source",
        "pipeline_version",
        "model_id",
        "canonical_name",
        "mention_variants",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        row = {**row, "mention_variants": json.dumps(row["mention_variants"], ensure_ascii=False)}
        writer.writerow(row)
    return buffer.getvalue()
