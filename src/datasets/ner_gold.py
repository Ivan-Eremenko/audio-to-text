"""Load, save, and validate manual gold NER annotations."""

from __future__ import annotations

import json
from pathlib import Path

from src.contracts.entities import GoldEntityMention, ValidationIssue, ValidationReport
from src.contracts.transcript import DEFAULT_DURATION_TOLERANCE_SEC, MeetingTranscript, SpeakerTurn, TranscriptSegment
from src.datasets.turns import TurnBuildConfig, build_speaker_turns, find_turn_for_id, map_mention_to_segment_ids

TIME_TOLERANCE_SEC = DEFAULT_DURATION_TOLERANCE_SEC


def gold_path_for_sample(
    sample_id: str,
    gold_dir: Path | str = "datasets/ner_gold",
    version: str | None = None,
) -> Path:
    """Return canonical JSONL path for a sample's gold mentions."""
    base = Path(gold_dir)
    if version:
        base = base / version
    return base / f"{sample_id}_mentions.jsonl"


def load_gold_mentions(path: Path | str) -> list[GoldEntityMention]:
    """Read gold mentions from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        return []

    mentions: list[GoldEntityMention] = []
    for line_number, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_number} of {file_path}") from exc
        mentions.append(GoldEntityMention.model_validate(payload))
    return mentions


def save_gold_mentions(path: Path | str, mentions: list[GoldEntityMention]) -> None:
    """Write gold mentions to a JSONL file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [mention.model_dump_json() for mention in mentions]
    file_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _is_fatal_issue(issue: ValidationIssue) -> bool:
    return not issue.issue_type.endswith("_warning")


def _validate_legacy_segment_mention(
    *,
    mention: GoldEntityMention,
    index: int,
    segments_by_id: dict[str, TranscriptSegment],
    issues: list[ValidationIssue],
    seen_keys: dict[tuple[str, str, str], int],
) -> None:
    segment_id = mention.segment_id
    if segment_id is None:
        issues.append(
            ValidationIssue(
                issue_type="missing_annotation_target",
                message="mention must include turn_id or segment_id",
                candidate_index=index,
            )
        )
        return

    segment = segments_by_id.get(segment_id)
    if segment is None:
        issues.append(
            ValidationIssue(
                issue_type="unknown_segment",
                message=f"segment_id {segment_id!r} not in transcript",
                segment_id=segment_id,
                candidate_index=index,
            )
        )
        return

    if not mention.mention_text or not mention.mention_text.strip():
        issues.append(
            ValidationIssue(
                issue_type="empty_mention",
                message="mention_text must be non-empty",
                segment_id=segment_id,
                candidate_index=index,
            )
        )
        return

    if mention.mention_text.lower() not in segment.text.lower():
        issues.append(
            ValidationIssue(
                issue_type="mention_not_in_segment",
                message="mention_text not found in source segment text",
                segment_id=segment_id,
                candidate_index=index,
            )
        )

    if (
        mention.start_time is not None
        and mention.end_time is not None
        and mention.start_time > mention.end_time
    ):
        issues.append(
            ValidationIssue(
                issue_type="invalid_time_range",
                message="start_time must be <= end_time",
                segment_id=segment_id,
                candidate_index=index,
            )
        )

    if mention.start_time is not None and mention.start_time < segment.start_time - TIME_TOLERANCE_SEC:
        issues.append(
            ValidationIssue(
                issue_type="time_bounds",
                message="start_time is before segment start",
                segment_id=segment_id,
                candidate_index=index,
            )
        )
    if mention.end_time is not None and mention.end_time > segment.end_time + TIME_TOLERANCE_SEC:
        issues.append(
            ValidationIssue(
                issue_type="time_bounds",
                message="end_time is after segment end",
                segment_id=segment_id,
                candidate_index=index,
            )
        )

    duplicate_key = (
        segment_id,
        mention.mention_text.lower().strip(),
        mention.category,
    )
    if duplicate_key in seen_keys:
        issues.append(
            ValidationIssue(
                issue_type="duplicate_mention_warning",
                message=(
                    "duplicate annotation for the same segment, mention_text, and category "
                    f"(first at index {seen_keys[duplicate_key]})"
                ),
                segment_id=segment_id,
                candidate_index=index,
            )
        )
    else:
        seen_keys[duplicate_key] = index


def _validate_turn_mention(
    *,
    mention: GoldEntityMention,
    index: int,
    turn: SpeakerTurn,
    issues: list[ValidationIssue],
    seen_keys: dict[tuple[str, str, str], int],
) -> None:
    turn_id = mention.turn_id
    assert turn_id is not None

    if not mention.mention_text or not mention.mention_text.strip():
        issues.append(
            ValidationIssue(
                issue_type="empty_mention",
                message="mention_text must be non-empty",
                segment_id=turn.segments[0].segment_id if turn.segments else None,
                candidate_index=index,
            )
        )
        return

    turn_text = turn.text or ""
    if mention.mention_text.lower() not in turn_text.lower():
        issues.append(
            ValidationIssue(
                issue_type="mention_not_in_turn",
                message="mention_text not found in source turn text",
                segment_id=turn.segments[0].segment_id if turn.segments else None,
                candidate_index=index,
            )
        )

    turn_segment_ids = {segment.segment_id for segment in turn.segments}
    segment_ids = list(mention.segment_ids)
    if not segment_ids and mention.segment_id:
        segment_ids = [mention.segment_id]

    if segment_ids:
        invalid_ids = sorted(set(segment_ids) - turn_segment_ids)
        if invalid_ids:
            issues.append(
                ValidationIssue(
                    issue_type="invalid_turn_segment_ids",
                    message=f"segment_ids not in turn source segments: {invalid_ids!r}",
                    segment_id=invalid_ids[0],
                    candidate_index=index,
                )
            )
    else:
        inferred = map_mention_to_segment_ids(turn=turn, mention_text=mention.mention_text)
        if not inferred:
            issues.append(
                ValidationIssue(
                    issue_type="mention_segment_mapping",
                    message="could not map mention_text to source segment ids within turn",
                    segment_id=turn.segments[0].segment_id if turn.segments else None,
                    candidate_index=index,
                )
            )

    if (
        mention.speaker_label is not None
        and turn.speaker_label is not None
        and mention.speaker_label != turn.speaker_label
    ):
        issues.append(
            ValidationIssue(
                issue_type="speaker_mismatch",
                message="speaker_label does not match turn speaker",
                segment_id=turn.segments[0].segment_id if turn.segments else None,
                candidate_index=index,
            )
        )

    if (
        mention.start_time is not None
        and mention.end_time is not None
        and mention.start_time > mention.end_time
    ):
        issues.append(
            ValidationIssue(
                issue_type="invalid_time_range",
                message="start_time must be <= end_time",
                segment_id=turn.segments[0].segment_id if turn.segments else None,
                candidate_index=index,
            )
        )

    if mention.start_time is not None and mention.start_time < turn.start_time - TIME_TOLERANCE_SEC:
        issues.append(
            ValidationIssue(
                issue_type="time_bounds",
                message="start_time is before turn start",
                segment_id=turn.segments[0].segment_id if turn.segments else None,
                candidate_index=index,
            )
        )
    if mention.end_time is not None and mention.end_time > turn.end_time + TIME_TOLERANCE_SEC:
        issues.append(
            ValidationIssue(
                issue_type="time_bounds",
                message="end_time is after turn end",
                segment_id=turn.segments[0].segment_id if turn.segments else None,
                candidate_index=index,
            )
        )

    duplicate_key = (
        turn_id,
        mention.mention_text.lower().strip(),
        mention.category,
    )
    if duplicate_key in seen_keys:
        issues.append(
            ValidationIssue(
                issue_type="duplicate_mention_warning",
                message=(
                    "duplicate annotation for the same turn, mention_text, and category "
                    f"(first at index {seen_keys[duplicate_key]})"
                ),
                segment_id=turn.segments[0].segment_id if turn.segments else None,
                candidate_index=index,
            )
        )
    else:
        seen_keys[duplicate_key] = index


def validate_gold_mentions(
    mentions: list[GoldEntityMention],
    *,
    transcript: MeetingTranscript,
    turn_config: TurnBuildConfig | None = None,
) -> ValidationReport:
    """Validate gold mentions against source transcript segments or speaker turns."""
    segments_by_id = {segment.segment_id: segment for segment in transcript.segments}
    issues: list[ValidationIssue] = []
    seen_keys: dict[tuple[str, str, str], int] = {}
    turns_cache: dict[str, list[SpeakerTurn]] = {}

    for index, mention in enumerate(mentions):
        if mention.turn_id:
            if mention.sample_id not in turns_cache:
                turns_cache[mention.sample_id] = build_speaker_turns(
                    transcript,
                    sample_id=mention.sample_id,
                    config=turn_config,
                )
            turns = turns_cache[mention.sample_id]
            try:
                turn = find_turn_for_id(turns, mention.turn_id)
            except KeyError:
                issues.append(
                    ValidationIssue(
                        issue_type="unknown_turn",
                        message=f"turn_id {mention.turn_id!r} not in transcript turns",
                        segment_id=mention.segment_id,
                        candidate_index=index,
                    )
                )
                continue

            _validate_turn_mention(
                mention=mention,
                index=index,
                turn=turn,
                issues=issues,
                seen_keys=seen_keys,
            )
            continue

        _validate_legacy_segment_mention(
            mention=mention,
            index=index,
            segments_by_id=segments_by_id,
            issues=issues,
            seen_keys=seen_keys,
        )

    return ValidationReport(
        valid=not any(_is_fatal_issue(issue) for issue in issues),
        issues=issues,
    )
