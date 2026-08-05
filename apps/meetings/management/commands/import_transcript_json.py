from django.core.management.base import BaseCommand, CommandError

from apps.meetings.importers import (
    TranscriptImportError,
    TranscriptReimportBlockedError,
    import_transcript_file,
)


class Command(BaseCommand):
    help = 'Import meeting transcript from JSON file'

    def add_arguments(self, parser):
        parser.add_argument('json_file', type=str, help='Path to transcript JSON file')
        parser.add_argument('--project', type=str, help='Project name (will be created if not exists)')
        parser.add_argument('--meeting-title', type=str, help='Meeting title (defaults to filename)')
        parser.add_argument('--sample-id', type=str, help='Sample ID for turn ID generation (defaults to transcript_id)')
        parser.add_argument('--force', action='store_true', help='Allow re-import when existing mentions are present')

    def handle(self, *args, **options):
        json_path = options['json_file']
        project_name = options.get('project') or 'Default Project'
        meeting_title = options.get('meeting_title')
        sample_id = options.get('sample_id')
        force = options.get('force')

        try:
            result = import_transcript_file(
                json_path,
                project_name=project_name,
                meeting_title=meeting_title,
                sample_id=sample_id,
                force=force,
            )
        except TranscriptReimportBlockedError as exc:
            self.stdout.write(
                self.style.WARNING(
                    f"Meeting '{exc.meeting_title}' already exists. Updating existing records."
                )
            )
            raise CommandError(str(exc)) from exc
        except TranscriptImportError as exc:
            raise CommandError(str(exc)) from exc

        if not result.created:
            self.stdout.write(
                self.style.WARNING(
                    f"Meeting '{result.meeting.title}' already exists. Updating existing records."
                )
            )

        self.stdout.write(
            self.style.SUCCESS(
                f"Successfully imported transcript for meeting '{result.meeting.title}'"
            )
        )
