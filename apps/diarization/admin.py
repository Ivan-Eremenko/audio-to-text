from django.contrib import admin
from .models import DiarizationRun, TranscriptSegment, SpeakerTurn, SpeakerTurnSegment, SpeakerAudioSample

class SpeakerTurnSegmentInline(admin.TabularInline):
    model = SpeakerTurnSegment
    extra = 0

@admin.register(DiarizationRun)
class DiarizationRunAdmin(admin.ModelAdmin):
    list_display = ('meeting', 'mode', 'speaker_count', 'mlflow_run_id')
    list_filter = ('mode',)
    search_fields = ('mlflow_run_id',)

@admin.register(TranscriptSegment)
class TranscriptSegmentAdmin(admin.ModelAdmin):
    list_display = ('meeting', 'meeting_speaker', 'start_s', 'end_s', 'text_snippet')
    list_filter = ('meeting',)
    search_fields = ('text',)

    def text_snippet(self, obj):
        return obj.text[:50] + '...' if len(obj.text) > 50 else obj.text

@admin.register(SpeakerTurn)
class SpeakerTurnAdmin(admin.ModelAdmin):
    list_display = ('meeting', 'meeting_speaker', 'start_s', 'end_s', 'text_snippet')
    list_filter = ('meeting',)
    search_fields = ('text',)
    inlines = [SpeakerTurnSegmentInline]

    def text_snippet(self, obj):
        return obj.text[:50] + '...' if len(obj.text) > 50 else obj.text

@admin.register(SpeakerAudioSample)
class SpeakerAudioSampleAdmin(admin.ModelAdmin):
    list_display = ('meeting_speaker', 'start_s', 'end_s', 'is_centroid_example')
    list_filter = ('is_centroid_example',)
