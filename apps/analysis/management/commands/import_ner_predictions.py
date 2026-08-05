from django.core.management.base import BaseCommand, CommandError

from apps.analysis.ner_runner import (
    NerRunError,
    load_ner_predictions_from_jsonl,
    resolve_meeting_for_predictions,
    run_ner_predictions_for_meeting,
)


class Command(BaseCommand):
    help = 'Import NER predictions from JSONL file'

    def add_arguments(self, parser):
        parser.add_argument('jsonl_file', type=str, help='Path to NER predictions JSONL file')
        parser.add_argument('--meeting-id', type=str, help='Meeting UUID (if not provided, will try to match by sample_id)')
        parser.add_argument('--pipeline-version', type=str, default='v1.0', help='Pipeline version')
        parser.add_argument('--review-threshold', type=float, default=0.7, help='Confidence threshold for human review')
        parser.add_argument('--allow-unknown-categories', action='store_true', help='Map unknown categories to business_process')

    def handle(self, *args, **options):
        jsonl_path = options['jsonl_file']
        meeting_id = options.get('meeting_id')
        pipeline_version = options['pipeline_version']
        review_threshold = options['review_threshold']
        allow_unknown_categories = options['allow_unknown_categories']

        try:
            predictions = load_ner_predictions_from_jsonl(jsonl_path)
        except NerRunError as exc:
            raise CommandError(str(exc)) from exc

        if not predictions:
            self.stdout.write(self.style.WARNING("No predictions found in file"))
            return

        try:
            resolved = resolve_meeting_for_predictions(
                predictions,
                meeting_id=meeting_id,
            )
        except NerRunError as exc:
            raise CommandError(str(exc)) from exc

        meeting = resolved.meeting
        if resolved.match_method == "title_fallback":
            sample_id = predictions[0].get("sample_id")
            self.stdout.write(self.style.WARNING(
                f"Matched meeting by title fallback for sample_id '{sample_id}'."
            ))
        elif resolved.match_method == "transcript_path_fallback":
            sample_id = predictions[0].get("sample_id")
            self.stdout.write(self.style.WARNING(
                f"Matched meeting by transcript path fallback for sample_id '{sample_id}'."
            ))

        self.stdout.write(self.style.SUCCESS(
            f"Importing predictions for meeting: {meeting.title} ({meeting.id})"
        ))

        try:
            result = run_ner_predictions_for_meeting(
                meeting,
                predictions,
                pipeline_version=pipeline_version,
                review_threshold=review_threshold,
                allow_unknown_categories=allow_unknown_categories,
                source="pipeline",
            )
        except NerRunError as exc:
            raise CommandError(str(exc)) from exc

        for warning in result.warnings:
            self.stdout.write(self.style.WARNING(warning))

        self.stdout.write(self.style.SUCCESS(
            f"Successfully imported {result.mentions_created} NER predictions"
        ))
