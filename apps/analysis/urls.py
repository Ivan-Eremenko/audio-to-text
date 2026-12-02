from django.urls import path

from apps.analysis import views

app_name = "analysis"

urlpatterns = [
    path("pipeline/", views.pipeline_status, name="pipeline"),
    path(
        "pipeline/meetings/<uuid:meeting_id>/status/",
        views.pipeline_meeting_status,
        name="pipeline_meeting_status",
    ),
    path("review/", views.review_queue, name="review_queue"),
    path(
        "review/prune-ner-history/",
        views.prune_superseded_ner_history,
        name="prune_superseded_ner_history",
    ),
    path("entities/", views.entity_dictionary, name="entity_dictionary"),
    path(
        "entities/cleanup-orphans/",
        views.cleanup_orphan_entities,
        name="cleanup_orphan_entities",
    ),
    path(
        "entities/<uuid:entity_id>/meetings/",
        views.entity_meetings,
        name="entity_meetings",
    ),
    path(
        "meetings/<uuid:meeting_id>/ner/runs/",
        views.meeting_ner_runs,
        name="meeting_ner_runs",
    ),
    path(
        "meetings/<uuid:meeting_id>/ner/run/",
        views.run_meeting_ner,
        name="run_meeting_ner",
    ),
    path(
        "meetings/<uuid:meeting_id>/ner/live/start/",
        views.start_live_meeting_ner,
        name="start_live_meeting_ner",
    ),
    path(
        "meetings/<uuid:meeting_id>/ner/live/status/",
        views.meeting_ner_status,
        name="meeting_ner_status",
    ),
    path(
        "meetings/<uuid:meeting_id>/entity-summaries/start/",
        views.start_entity_summary_job,
        name="start_entity_summary_job",
    ),
    path(
        "meetings/<uuid:meeting_id>/entity-summaries/status/",
        views.meeting_entity_summary_status,
        name="meeting_entity_summary_status",
    ),
    path(
        "meetings/<uuid:meeting_id>/entity-summaries/delete/",
        views.delete_entity_summaries,
        name="delete_entity_summaries",
    ),
    path(
        "meetings/<uuid:meeting_id>/entity-summaries/delete-by-category/",
        views.delete_entity_summaries_by_category,
        name="delete_entity_summaries_by_category",
    ),
    path(
        "meetings/<uuid:meeting_id>/entity-summaries/export.json",
        views.export_entity_summaries,
        name="export_entity_summaries",
    ),
    path(
        "meetings/<uuid:meeting_id>/meeting-context/start/",
        views.start_meeting_context_job,
        name="start_meeting_context_job",
    ),
    path(
        "meetings/<uuid:meeting_id>/meeting-context/status/",
        views.meeting_context_job_status,
        name="meeting_context_job_status",
    ),
    path(
        "meetings/<uuid:meeting_id>/meeting-context/delete/",
        views.delete_meeting_context_view,
        name="delete_meeting_context",
    ),
    path(
        "meetings/<uuid:meeting_id>/meeting-context/export.json",
        views.export_meeting_context_json,
        name="export_meeting_context",
    ),
    path(
        "meetings/<uuid:meeting_id>/meeting-context/",
        views.meeting_context_panel,
        name="meeting_context_panel",
    ),
    path(
        "mentions/<uuid:mention_id>/entities/create-and-link/",
        views.create_and_link_entity,
        name="create_and_link_entity",
    ),
    path(
        "mentions/<uuid:mention_id>/<str:action>/",
        views.mention_action,
        name="mention_action",
    ),
    path("mentions/bulk-review/", views.bulk_review, name="bulk_review"),
    path("meetings/<uuid:meeting_id>/mentions/edit/", views.inline_editor, name="inline_editor"),
    path("meetings/<uuid:meeting_id>/mentions/mark-all-reviewed/", views.mark_all_reviewed, name="mark_all_reviewed"),
    path(
        "meetings/<uuid:meeting_id>/entities/bulk-recategorize/",
        views.bulk_recategorize_entity,
        name="bulk_recategorize_entity",
    ),
]
