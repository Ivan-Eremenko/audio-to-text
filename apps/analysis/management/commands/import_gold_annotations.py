import json
import os
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction

from apps.meetings.models import Meeting
from apps.meetings.utils import normalize_sample_id
from apps.diarization.models import SpeakerTurn
from apps.analysis.models import EntityMention, EntityMentionEvent, EntityDictionary
from apps.analysis.services import record_gold_import_metadata
from apps.analysis.utils import normalize_import_category

class Command(BaseCommand):
    help = 'Import Gold NER annotations from JSONL file'

    def add_arguments(self, parser):
        parser.add_argument('jsonl_file', type=str, help='Path to Gold annotations JSONL file')
        parser.add_argument('--meeting-id', type=str, help='Meeting UUID')
        parser.add_argument('--gold-version', type=str, default='v2', help='Gold version tag')
        parser.add_argument('--allow-unknown-categories', action='store_true', help='Map unknown categories to business_process')

    def handle(self, *args, **options):
        jsonl_path = options['jsonl_file']
        meeting_id = options.get('meeting_id')
        gold_version = options['gold_version']
        allow_unknown_categories = options['allow_unknown_categories']

        if not os.path.exists(jsonl_path):
            raise CommandError(f"File {jsonl_path} does not exist")

        annotations = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                if line.strip():
                    annotations.append(json.loads(line))

        if not annotations:
            self.stdout.write(self.style.WARNING("No annotations found in file"))
            return

        # Try to find meeting
        if meeting_id:
            try:
                meeting = Meeting.objects.get(id=meeting_id)
            except Meeting.DoesNotExist:
                raise CommandError(f"Meeting with ID {meeting_id} not found")
        else:
            sample_id = annotations[0].get('sample_id')
            if not sample_id:
                raise CommandError("No meeting_id provided and no sample_id found in annotations")
            canonical_sample_id = normalize_sample_id(sample_id)
            meeting = Meeting.objects.filter(sample_id=canonical_sample_id).first()
            if not meeting:
                meeting = Meeting.objects.filter(title__icontains=sample_id).first()
                if meeting:
                    self.stdout.write(self.style.WARNING(
                        f"Matched meeting by title fallback for sample_id '{sample_id}'."
                    ))
            if not meeting:
                meeting = Meeting.objects.filter(transcript_json_path__icontains=sample_id).first()
                if meeting:
                    self.stdout.write(self.style.WARNING(
                        f"Matched meeting by transcript path fallback for sample_id '{sample_id}'."
                    ))
            if not meeting:
                raise CommandError(f"Could not find meeting matching sample_id '{sample_id}'")

        self.stdout.write(self.style.SUCCESS(f"Importing Gold annotations for meeting: {meeting.title}"))

        with transaction.atomic():
            mentions_imported = 0
            turns_matched = 0
            rows_with_turn_id = 0
            for ann in annotations:
                turn_id = ann.get('turn_id')
                if not turn_id:
                    continue
                rows_with_turn_id += 1
                
                try:
                    turn = SpeakerTurn.objects.get(meeting=meeting, source_turn_id=turn_id)
                except SpeakerTurn.DoesNotExist:
                    self.stdout.write(self.style.WARNING(f"SpeakerTurn {turn_id} not found. Skipping."))
                    continue
                turns_matched += 1

                try:
                    category = normalize_import_category(
                        ann.get('category'),
                        allow_unknown=allow_unknown_categories,
                    )
                except ValueError as exc:
                    raise CommandError(str(exc))
                
                # 2. Entity Dictionary handling
                canonical_name = ann.get('canonical_name') or ann.get('normalized_name') or ann.get('mention_text')
                entity, _ = EntityDictionary.objects.get_or_create(
                    project=meeting.project,
                    canonical_name=canonical_name,
                    category=category,
                    defaults={
                        'source': f'gold_{gold_version}',
                        'canonicalization_method': 'manual',
                        'aliases': ann.get('mention_variants', [])
                    }
                )
                
                # Update aliases if needed
                if ann.get('mention_variants'):
                    new_aliases = list(set(entity.aliases + ann.get('mention_variants')))
                    if len(new_aliases) > len(entity.aliases):
                        entity.aliases = new_aliases
                        entity.save()

                defaults = {
                    "meeting_speaker": turn.meeting_speaker,
                    "start_s": ann.get('start_s', ann.get('start_time')),
                    "end_s": ann.get('end_s', ann.get('end_time')),
                    "model_id": ann.get('model_id', 'manual'),
                    "confidence": 1.0,
                    "needs_human_review": False,
                    "coref_resolved": ann.get('coref_resolved', False),
                    "is_gold": True,
                    "annotation_source": ann.get('annotation_source', f'gold_{gold_version}'),
                    "adjudication_status": EntityMention.AdjudicationStatus.APPROVED,
                    "raw_payload": ann,
                }
                mention, created = EntityMention.objects.update_or_create(
                    meeting=meeting,
                    speaker_turn=turn,
                    entity=entity,
                    mention_text=ann.get('mention_text', ''),
                    normalized_text=ann.get('normalized_name', ''),
                    category=category,
                    pipeline_version=gold_version,
                    defaults=defaults,
                )
                
                EntityMentionEvent.objects.create(
                    mention=mention,
                    event_type=(
                        EntityMentionEvent.EventType.CREATED_BY_GOLD
                        if created
                        else EntityMentionEvent.EventType.CHANGED
                    ),
                    source='import',
                    metadata={
                        'annotation': ann,
                        'import_action': 'created' if created else 'updated',
                    },
                )
                mentions_imported += 1

            if rows_with_turn_id and turns_matched == 0:
                raise CommandError(
                    f"No SpeakerTurn rows matched {rows_with_turn_id} annotated turn_id values "
                    f"for meeting '{meeting.title}' (sample_id='{meeting.sample_id}')."
                )
            if mentions_imported == 0:
                raise CommandError(
                    f"No Gold annotations were imported from {len(annotations)} input rows."
                )

            # Gold is curated data, not an NER run: ner_status stays unchanged.
            record_gold_import_metadata(
                meeting,
                gold_version=gold_version,
                mentions_imported=mentions_imported,
            )

        self.stdout.write(self.style.SUCCESS(f"Successfully imported {mentions_imported} Gold annotations"))
