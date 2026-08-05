"""Review LLM NER drafts and write adjudicated gold JSONL."""

from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, get_args

from src.contracts.entities import EntityCategory, GoldEntityMention
from src.datasets.ner_gold import load_gold_mentions
from src.datasets.sample_loader import load_sample

ALLOWED_CATEGORIES = set(get_args(EntityCategory))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load raw JSONL records."""
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    """Append one JSON row, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def progress_path_for(output_path: Path) -> Path:
    return output_path.with_suffix(output_path.suffix + ".progress.json")


def load_progress(output_path: Path) -> int:
    progress_path = progress_path_for(output_path)
    if not progress_path.exists():
        return 0
    payload = json.loads(progress_path.read_text(encoding="utf-8"))
    return int(payload.get("next_index", 0))


def save_progress(output_path: Path, next_index: int) -> None:
    progress_path = progress_path_for(output_path)
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(json.dumps({"next_index": next_index}, indent=2) + "\n", encoding="utf-8")


def draft_to_gold(
    draft: dict[str, Any],
    *,
    transcript_id: str,
    annotation_source: str = "llm_draft_adjudicated_v1",
) -> GoldEntityMention:
    """Convert one accepted draft candidate into a gold mention."""
    segment_id = str(draft["segment_id"])
    return GoldEntityMention(
        sample_id=str(draft["sample_id"]),
        transcript_id=transcript_id,
        turn_id=draft.get("turn_id") or draft.get("chunk_id"),
        segment_ids=[segment_id],
        segment_id=None,
        speaker_label=draft.get("speaker_label"),
        start_time=draft.get("start_time"),
        end_time=draft.get("end_time"),
        mention_text=str(draft["mention_text"]),
        normalized_name=str(draft["normalized_name"]),
        category=draft["category"],
        annotator="manual",
        annotation_source=annotation_source,
        comment=draft.get("comment"),
    )


def v0_mentions_for_turn(v0_mentions: list[GoldEntityMention], turn_id: str | None) -> list[GoldEntityMention]:
    if turn_id is None:
        return []
    return [mention for mention in v0_mentions if mention.turn_id == turn_id]


def format_diff(draft: dict[str, Any], v0_mentions: list[GoldEntityMention]) -> str:
    """Return a compact diff against v0 mentions from the same turn."""
    draft_line = f"+ {draft.get('category')} | {draft.get('mention_text')} -> {draft.get('normalized_name')}"
    if not v0_mentions:
        return "\n".join(["v0: (none for this turn)", draft_line])

    v0_lines = [
        f"- {mention.category} | {mention.mention_text} -> {mention.normalized_name}"
        for mention in v0_mentions
    ]
    return "\n".join(difflib.unified_diff(v0_lines, [draft_line], fromfile="v0", tofile="draft", lineterm=""))


def edit_inline(label: str, current: str) -> str:
    value = input(f"{label} [{current}]: ").strip()
    return value or current


def edit_category(current: str) -> str:
    choices = ", ".join(sorted(ALLOWED_CATEGORIES))
    while True:
        value = input(f"category [{current}] ({choices}): ").strip() or current
        if value in ALLOWED_CATEGORIES:
            return value
        print(f"Invalid category: {value!r}")


def edit_mention_text(current: str) -> str:
    editor = os.environ.get("EDITOR")
    if not editor:
        return edit_inline("mention_text", current)

    with tempfile.NamedTemporaryFile("w+", suffix=".txt", encoding="utf-8") as handle:
        handle.write(current)
        handle.flush()
        subprocess.run([editor, handle.name], check=True)
        handle.seek(0)
        return handle.read().strip()


def validate_mention_text(mention_text: str, source_text: str) -> bool:
    return mention_text.lower() in source_text.lower()


def source_text_for_draft(draft: dict[str, Any], segments_by_id: dict[str, str]) -> str:
    return segments_by_id.get(str(draft.get("segment_id")), "")


def interactive_review(
    draft: dict[str, Any],
    *,
    source_text: str,
    v0_mentions: list[GoldEntityMention],
) -> tuple[str, dict[str, Any]]:
    """Return action and possibly edited draft."""
    edited = dict(draft)
    while True:
        print("\n" + "=" * 80)
        print(f"Sample: {edited.get('sample_id')}  Turn: {edited.get('turn_id')}  Segment: {edited.get('segment_id')}")
        print(f"Source: {source_text}")
        print(format_diff(edited, v0_mentions))
        action = input("[a]ccept [r]eject [c]ategory [m]ention [n]ormalized [u]ncertain [s]kip [q]uit: ").strip()

        if action in {"a", "accept"}:
            return "accept", edited
        if action in {"r", "reject"}:
            return "reject", edited
        if action in {"u", "uncertain"}:
            edited["comment"] = edit_inline("uncertainty comment", edited.get("comment") or "uncertain")
            return "uncertain", edited
        if action in {"s", "skip"}:
            return "skip", edited
        if action in {"q", "quit"}:
            return "quit", edited
        if action in {"c", "category"}:
            edited["category"] = edit_category(str(edited["category"]))
            continue
        if action in {"n", "normalized"}:
            edited["normalized_name"] = edit_inline("normalized_name", str(edited["normalized_name"]))
            continue
        if action in {"m", "mention"}:
            edited["mention_text"] = edit_mention_text(str(edited["mention_text"]))
            if not validate_mention_text(str(edited["mention_text"]), source_text):
                confirm = input("mention_text is not verbatim in source. Keep anyway? [y/N]: ").strip().lower()
                if confirm not in {"y", "yes"}:
                    continue
            continue
        print(f"Unknown action: {action!r}")


def adjudicate_drafts(
    *,
    draft_path: Path,
    output_path: Path,
    sample_id: str,
    samples_dir: Path,
    v0_gold_dir: Path,
    resume: bool = False,
    auto_accept: bool = False,
) -> dict[str, int]:
    """Review draft rows and write accepted gold mentions."""
    loaded = load_sample(sample_id, samples_dir=samples_dir)
    segments_by_id = {segment.segment_id: segment.text for segment in loaded.transcript.segments}
    drafts = load_jsonl(draft_path)
    v0_path = v0_gold_dir / f"{sample_id}_mentions.jsonl"
    v0_mentions = load_gold_mentions(v0_path)

    if output_path.exists() and not resume:
        raise FileExistsError(f"Output already exists; use --resume to continue: {output_path}")

    start_index = load_progress(output_path) if resume else 0
    counts = {"accepted": 0, "rejected": 0, "uncertain": 0, "skipped": 0}

    for index, draft in enumerate(drafts[start_index:], start=start_index):
        source_text = source_text_for_draft(draft, segments_by_id)
        turn_v0 = v0_mentions_for_turn(v0_mentions, draft.get("turn_id") or draft.get("chunk_id"))
        action, reviewed = ("accept", draft) if auto_accept else interactive_review(
            draft,
            source_text=source_text,
            v0_mentions=turn_v0,
        )

        if action == "quit":
            break
        if action in {"accept", "uncertain"}:
            gold = draft_to_gold(reviewed, transcript_id=loaded.transcript.transcript_id)
            if action == "uncertain" and not gold.comment:
                gold = gold.model_copy(update={"comment": "uncertain"})
            append_jsonl(output_path, gold.model_dump())
            counts["accepted" if action == "accept" else "uncertain"] += 1
        elif action == "reject":
            counts["rejected"] += 1
        elif action == "skip":
            counts["skipped"] += 1

        save_progress(output_path, index + 1)

    return counts


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review LLM NER draft JSONL and write adjudicated gold.")
    parser.add_argument("--draft", required=True, type=Path, help="Draft JSONL from benchmark --gold-draft")
    parser.add_argument("--sample", required=True, help="Sample id from datasets/samples/manifest.json")
    parser.add_argument("--output", required=True, type=Path, help="Output adjudicated JSONL path")
    parser.add_argument("--samples-dir", default=Path("datasets/samples"), type=Path)
    parser.add_argument("--v0-gold-dir", default=Path("datasets/ner_gold/v0"), type=Path)
    parser.add_argument("--resume", action="store_true", help="Continue from output progress sidecar")
    parser.add_argument("--auto-accept", action="store_true", help="Accept all draft rows without prompting")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    counts = adjudicate_drafts(
        draft_path=args.draft,
        output_path=args.output,
        sample_id=args.sample,
        samples_dir=args.samples_dir,
        v0_gold_dir=args.v0_gold_dir,
        resume=args.resume,
        auto_accept=args.auto_accept,
    )
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
