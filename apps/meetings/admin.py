from django.contrib import admin
from .models import AsrRunJob, Speaker, Meeting, MeetingSpeaker

class MeetingSpeakerInline(admin.TabularInline):
    model = MeetingSpeaker
    extra = 0

@admin.register(Speaker)
class SpeakerAdmin(admin.ModelAdmin):
    list_display = ('display_name', 'project', 'speaker_type', 'is_internal')
    list_filter = ('project', 'speaker_type', 'is_internal')
    search_fields = ('display_name',)

@admin.register(Meeting)
class MeetingAdmin(admin.ModelAdmin):
    list_display = ('title', 'sample_id', 'project', 'meeting_date', 'duration_s', 'language')
    list_filter = ('project', 'meeting_date', 'language')
    search_fields = ('title', 'sample_id')
    inlines = [MeetingSpeakerInline]

@admin.register(MeetingSpeaker)
class MeetingSpeakerAdmin(admin.ModelAdmin):
    list_display = ('meeting', 'local_label', 'speaker', 'is_identified')
    list_filter = ('meeting', 'is_identified')
    search_fields = ('local_label',)


@admin.register(AsrRunJob)
class AsrRunJobAdmin(admin.ModelAdmin):
    list_display = ('id', 'meeting', 'status', 'enable_diarization', 'created_at', 'completed_at')
    list_filter = ('status', 'enable_diarization')
    search_fields = ('meeting__title', 'error_code', 'error_message')
    readonly_fields = ('created_at', 'started_at', 'completed_at', 'updated_at')
