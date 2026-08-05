"""CLI to validate gold NER annotations against a sample transcript."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.datasets.ner_gold import gold_path_for_sample, load_gold_mentions, validate_gold_mentions
from src.datasets.sample_loader import load_sample


def _format_issues(report) -> str:
    if not report.issues:
        return "  (none)"
    lines: list[str] = []
    for issue in report.issues:
        location = []
        if issue.segment_id is not None:
            location.append(f"segment={issue.segment_id!r}")
        if issue.candidate_index is not None:
            location.append(f"index={issue.candidate_index}")
        suffix = f" ({', '.join(location)})" if location else ""
        lines.append(f"  - [{issue.issue_type}] {issue.message}{suffix}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate gold NER JSONL for a sample transcript.")
    parser.add_argument(
        "--sample",
        required=True,
        help="Sample id from datasets/samples/manifest.json (e.g. demo_meeting)",
    )
    parser.add_argument(
        "--gold-dir",
        default="datasets/ner_gold",
        help="Directory containing <sample_id>_mentions.jsonl files",
    )
    parser.add_argument(
        "--samples-dir",
        default="datasets/samples",
        help="Directory containing sample manifest and JSON files",
    )
    args = parser.parse_args(argv)

    gold_path = gold_path_for_sample(args.sample, gold_dir=args.gold_dir)
    if not gold_path.exists():
        print(f"Gold file not found: {gold_path}")
        print("Mention count: 0")
        print("Issue count: 0")
        print("Valid: true")
        return 0

    loaded = load_sample(args.sample, samples_dir=args.samples_dir)
    mentions = load_gold_mentions(gold_path)
    if not mentions:
        print(f"Gold file is empty: {gold_path}")
        print("Mention count: 0")
        print("Issue count: 0")
        print("Valid: true")
        return 0

    report = validate_gold_mentions(mentions, transcript=loaded.transcript)
    print(f"Sample: {args.sample}")
    print(f"Gold file: {gold_path}")
    print(f"Mention count: {len(mentions)}")
    print(f"Issue count: {len(report.issues)}")
    print(f"Valid: {str(report.valid).lower()}")
    if report.issues:
        print("Issues:")
        print(_format_issues(report))
    return 0 if report.valid else 1


if __name__ == "__main__":
    sys.exit(main())
