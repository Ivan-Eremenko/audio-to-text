from django.contrib import admin

from .models import (
    ContradictionCandidate,
    EntityDictionary,
    EntityMention,
    EntityMentionEvent,
    EntitySummary,
    MeetingAnalysisState,
    MeetingSummary,
    MeetingSummaryRunJob,
)


class EntityMentionEventInline(admin.TabularInline):
    model = EntityMentionEvent
    extra = 0
    readonly_fields = (
        "actor_user",
        "event_type",
        "source",
        "field_changes",
        "metadata",
        "created_at",
    )
    can_delete = False


@admin.register(EntityDictionary)
class EntityDictionaryAdmin(admin.ModelAdmin):
    list_display = ("canonical_name", "category", "project", "source", "mention_count")
    list_filter = ("category", "project", "source")
    search_fields = ("canonical_name", "aliases")

    def mention_count(self, obj):
        return obj.mentions.count()


@admin.register(MeetingAnalysisState)
class MeetingAnalysisStateAdmin(admin.ModelAdmin):
    list_display = ("meeting", "ner_status", "pipeline_version", "completed_at")
    list_filter = ("ner_status", "pipeline_version")


@admin.register(EntityMention)
class EntityMentionAdmin(admin.ModelAdmin):
    list_display = (
        "mention_text",
        "category",
        "meeting",
        "adjudication_status",
        "needs_human_review",
        "is_gold",
    )
    list_filter = (
        "category",
        "adjudication_status",
        "needs_human_review",
        "is_gold",
        "pipeline_version",
    )
    search_fields = ("mention_text", "normalized_text")
    inlines = [EntityMentionEventInline]


@admin.register(EntityMentionEvent)
class EntityMentionEventAdmin(admin.ModelAdmin):
    list_display = ("mention", "event_type", "actor_user", "created_at")
    list_filter = ("event_type", "source")
    readonly_fields = (
        "mention",
        "actor_user",
        "event_type",
        "source",
        "field_changes",
        "metadata",
        "created_at",
    )


@admin.register(EntitySummary)
class EntitySummaryAdmin(admin.ModelAdmin):
    list_display = ("entity", "meeting", "meeting_speaker", "relation_type")
    list_filter = ("relation_type",)


@admin.register(MeetingSummary)
class MeetingSummaryAdmin(admin.ModelAdmin):
    list_display = (
        "meeting",
        "pipeline_version",
        "model_name",
        "is_stale",
        "embedded_at",
        "summary_text",
    )
    list_filter = ("pipeline_version", "is_stale", "model_name")
    search_fields = ("id", "transcript_input_hash", "meeting__title")
    readonly_fields = (
        "id",
        "transcript_input_hash",
        "context_source_text_hash",
        "generated_at",
        "stale_at",
        "embedded_at",
        "embedding_model_id",
        "embedding_pipeline_version",
        "embedding_source_text_hash",
        "embedding_model_input_hash",
    )


@admin.register(MeetingSummaryRunJob)
class MeetingSummaryRunJobAdmin(admin.ModelAdmin):
    list_display = (
        "meeting",
        "status",
        "chunks_processed",
        "chunks_total",
        "created_at",
        "completed_at",
    )
    list_filter = ("status",)
    search_fields = ("id", "error_code", "meeting__title")
    readonly_fields = (
        "id",
        "status",
        "chunks_total",
        "chunks_processed",
        "error_code",
        "error_message",
        "metadata",
        "created_at",
        "started_at",
        "completed_at",
        "updated_at",
    )


@admin.register(ContradictionCandidate)
class ContradictionCandidateAdmin(admin.ModelAdmin):
    list_display = ("entity", "status", "cosine_distance")
    search_fields = ("entity__canonical_name", "llm_verdict", "analyst_comment")
    readonly_fields = ("id",)
