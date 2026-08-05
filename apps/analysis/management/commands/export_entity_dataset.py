import os
from django.core.management.base import BaseCommand

from apps.analysis.exporters import (
    build_entity_export_queryset,
    entity_export_rows,
    render_entity_export,
)

class Command(BaseCommand):
    help = 'Export entity dataset to JSONL or CSV'

    def add_arguments(self, parser):
        parser.add_argument('--samples', nargs='+', help='Sample IDs (meeting titles or sample_ids) to export')
        parser.add_argument('--gold-only', action='store_true', help='Export only gold annotations')
        parser.add_argument('--scope', type=str, default='non_rejected', choices=['all', 'approved', 'gold_only', 'non_rejected'], help='Export scope')
        parser.add_argument('--format', type=str, default='jsonl', choices=['jsonl', 'csv'], help='Export format')
        parser.add_argument('--output', type=str, required=True, help='Output file path')

    def handle(self, *args, **options):
        samples = options.get('samples')
        scope = 'gold_only' if options['gold_only'] else options['scope']
        export_format = options['format']
        output_path = options['output']

        mentions = build_entity_export_queryset(samples=samples, scope=scope)

        if not mentions.exists():
            self.stdout.write(self.style.WARNING("No mentions found matching criteria"))
            return

        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(render_entity_export(entity_export_rows(mentions), export_format))

        self.stdout.write(self.style.SUCCESS(f"Successfully exported {mentions.count()} mentions to {output_path}"))
