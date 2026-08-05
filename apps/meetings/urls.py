from django.urls import path

from apps.meetings import views

app_name = "meetings"

urlpatterns = [
    path("", views.meeting_list, name="list"),
    path("export/", views.bulk_export, name="bulk_export"),
    path("delete/", views.bulk_delete, name="bulk_delete"),
    path("<uuid:meeting_id>/entities/quotes/", views.entity_quotes, name="entity_quotes"),
    path(
        "<uuid:meeting_id>/entities/normalize-perplexity/",
        views.normalize_entities_perplexity,
        name="normalize_entities_perplexity",
    ),
    path(
        "<uuid:meeting_id>/speakers/<uuid:meeting_speaker_id>/quotes/",
        views.speaker_quotes,
        name="speaker_quotes",
    ),
    path(
        "<uuid:meeting_id>/speakers/<uuid:meeting_speaker_id>/samples/<uuid:sample_id>/audio/",
        views.speaker_sample_audio,
        name="speaker_sample_audio",
    ),
    path("<uuid:meeting_id>/speakers/", views.meeting_speakers, name="speakers"),
    path("<uuid:meeting_id>/analytics/trigger/", views.trigger_analytics, name="trigger_analytics"),
    path("<uuid:meeting_id>/export/", views.meeting_export, name="export"),
    path("<uuid:meeting_id>/asr/start/", views.start_meeting_asr, name="start_meeting_asr"),
    path(
        "<uuid:meeting_id>/asr/process/",
        views.process_meeting_asr,
        name="process_meeting_asr",
    ),
    path("<uuid:meeting_id>/delete/", views.meeting_delete, name="delete"),
    path("<uuid:meeting_id>/rename/", views.meeting_rename, name="rename"),
    path("<uuid:meeting_id>/", views.meeting_detail, name="detail"),
]
