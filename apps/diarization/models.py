import uuid
from django.db import models


class DiarizationRun(models.Model):
    """
    Represents a single execution of the diarization pipeline.
    Tracks ML-related metadata, parameters, and performance metrics.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting = models.ForeignKey('meetings.Meeting', on_delete=models.CASCADE)
    # Reference to the experiment run in MLflow
    mlflow_run_id = models.TextField(blank=True)
    # Pipeline mode: 
    # 'asr_only' - skip diarization, 
    # 'train' - extract and save speaker embeddings, 
    # 'infer' - use existing model to identify speakers.
    mode = models.TextField(default='asr_only')
    # Technical stats for the ML pipeline
    speaker_count = models.IntegerField(null=True, blank=True)
    train_windows_count = models.IntegerField(null=True, blank=True)
    # Structured data for ML parameters, metrics, and training artifacts
    params = models.JSONField(default=dict)
    metrics = models.JSONField(default=dict)
    training_metadata = models.JSONField(default=dict)

    class Meta:
        db_table = 'diarization_runs'


class TranscriptSegment(models.Model):
    """
    A single unit of transcribed text (usually a sentence or a phrase) 
    with precise start and end timestamps.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    # Direct link to meeting is required because meeting_speaker can be NULL 
    # (e.g. in asr_only mode) and for performance/indexing reasons.
    meeting = models.ForeignKey('meetings.Meeting', on_delete=models.CASCADE)
    # The identified speaker for this segment
    meeting_speaker = models.ForeignKey(
        'meetings.MeetingSpeaker', on_delete=models.SET_NULL, null=True, blank=True
    )
    # Original ID from the transcription engine (e.g., Whisper segment index)
    source_segment_id = models.TextField()
    start_s = models.FloatField()
    end_s = models.FloatField()
    text = models.TextField()
    # Confidence score for the transcription
    prob = models.FloatField(null=True, blank=True)
    # Alternative speaker probability if diarization is ambiguous
    prob_second = models.FloatField(null=True, blank=True)
    speaker_second = models.TextField(blank=True)
    # Flag from HDBSCAN clustering: True if the segment was considered noise/outlier
    was_hdbscan_noise = models.BooleanField(default=False)
    # Real Time Factor for this specific segment's processing
    rtf = models.FloatField(null=True, blank=True)
    # Full raw output from the ML model for traceability
    raw_payload = models.JSONField(null=True, blank=True)

    class Meta:
        db_table = 'transcript_segments'
        unique_together = ('meeting', 'source_segment_id')


class SpeakerTurn(models.Model):
    """
    A continuous sequence of speech by a single speaker. 
    Aggregates multiple TranscriptSegments into a logical "paragraph".
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    # Direct link to meeting is required because meeting_speaker can be NULL 
    # (e.g. in asr_only mode) and for performance/indexing reasons.
    meeting = models.ForeignKey('meetings.Meeting', on_delete=models.CASCADE)
    meeting_speaker = models.ForeignKey(
        'meetings.MeetingSpeaker', on_delete=models.SET_NULL, null=True, blank=True
    )
    # Original ID from the diarization engine
    source_turn_id = models.TextField()
    start_s = models.FloatField()
    end_s = models.FloatField()
    text = models.TextField()
    # Overall confidence for this speaker turn
    confidence = models.FloatField(null=True, blank=True)

    class Meta:
        db_table = 'speaker_turns'
        unique_together = ('meeting', 'source_turn_id')


class SpeakerTurnSegment(models.Model):
    """
    Intermediate table to link SpeakerTurns with their constituent TranscriptSegments,
    preserving the chronological order.
    """
    speaker_turn = models.ForeignKey(SpeakerTurn, on_delete=models.CASCADE)
    transcript_segment = models.ForeignKey(TranscriptSegment, on_delete=models.CASCADE)
    position = models.IntegerField()

    class Meta:
        db_table = 'speaker_turn_segments'
        ordering = ['position']
        unique_together = ('speaker_turn', 'transcript_segment')


class SpeakerAudioSample(models.Model):
    """
    A short audio clip extracted for a specific speaker. 
    Used for UI display (speaker avatars) or as reference for ML clustering.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    meeting_speaker = models.ForeignKey('meetings.MeetingSpeaker', on_delete=models.CASCADE)
    start_s = models.FloatField()
    end_s = models.FloatField()
    # Path to the stored .wav/.mp3 snippet
    audio_path = models.TextField(blank=True)
    # Distance to the cluster centroid in embedding space (ML metric)
    distance_to_centroid = models.FloatField(null=True, blank=True)
    # True if this sample is the most representative for this speaker
    is_centroid_example = models.BooleanField(default=False)

    class Meta:
        db_table = 'speaker_audio_samples'
