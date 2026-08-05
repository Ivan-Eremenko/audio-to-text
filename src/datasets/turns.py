"""Build speaker-turn annotation units from transcript segments."""

from __future__ import annotations

from dataclasses import dataclass

from src.contracts.transcript import MeetingTranscript, SpeakerTurn, SpeakerTurnSegmentRef, TranscriptSegment

DEFAULT_MAX_GAP_SEC = 3.0
DEFAULT_MAX_TURN_SEC = 60.0


@dataclass(frozen=True)
class TurnBuildConfig:
    max_gap_sec: float = DEFAULT_MAX_GAP_SEC
    max_turn_sec: float = DEFAULT_MAX_TURN_SEC
    joiner: str = " "
    break_on_missing_speaker: bool = True


def _segment_gap_sec(previous: TranscriptSegment, current: TranscriptSegment) -> float:
    return max(0.0, current.start_time - previous.end_time)


def _should_break_turn(
    *,
    previous: TranscriptSegment,
    current: TranscriptSegment,
    turn_start_time: float,
    config: TurnBuildConfig,
) -> bool:
    if config.break_on_missing_speaker and (
        previous.speaker_label is None or current.speaker_label is None
    ):
        return True
    if previous.speaker_label != current.speaker_label:
        return True
    if _segment_gap_sec(previous, current) > config.max_gap_sec:
        return True
    if current.end_time - turn_start_time > config.max_turn_sec:
        return True
    return False


def _finalize_turn(
    *,
    turn_index: int,
    id_prefix: str,
    segments: list[TranscriptSegment],
    config: TurnBuildConfig,
) -> SpeakerTurn:
    parts: list[str] = []
    refs: list[SpeakerTurnSegmentRef] = []
    cursor = 0

    for position, segment in enumerate(segments):
        if position > 0:
            cursor += len(config.joiner)
        text_start = cursor
        cursor += len(segment.text)
        refs.append(
            SpeakerTurnSegmentRef(
                segment_id=segment.segment_id,
                position=position,
                start_time=segment.start_time,
                end_time=segment.end_time,
                text_start_char=text_start,
                text_end_char=cursor,
            )
        )
        parts.append(segment.text)

    text = config.joiner.join(parts)
    return SpeakerTurn(
        turn_id=f"turn_{id_prefix}_{turn_index:04d}",
        speaker_label=segments[0].speaker_label,
        start_time=segments[0].start_time,
        end_time=segments[-1].end_time,
        text=text,
        segments=refs,
    )


def build_speaker_turns(
    transcript: MeetingTranscript,
    *,
    sample_id: str | None = None,
    config: TurnBuildConfig | None = None,
) -> list[SpeakerTurn]:
    """Build deterministic speaker-turn annotation units from transcript segments."""
    build_config = config or TurnBuildConfig()
    id_prefix = sample_id or transcript.transcript_id

    non_empty_segments = [
        segment for segment in transcript.segments if segment.text.strip()
    ]

    if not non_empty_segments:
        return []

    turns: list[SpeakerTurn] = []
    current_group: list[TranscriptSegment] = [non_empty_segments[0]]

    for segment in non_empty_segments[1:]:
        previous = current_group[-1]
        turn_start_time = current_group[0].start_time
        if _should_break_turn(
            previous=previous,
            current=segment,
            turn_start_time=turn_start_time,
            config=build_config,
        ):
            turns.append(
                _finalize_turn(
                    turn_index=len(turns),
                    id_prefix=id_prefix,
                    segments=current_group,
                    config=build_config,
                )
            )
            current_group = [segment]
            continue

        current_group.append(segment)

    turns.append(
        _finalize_turn(
            turn_index=len(turns),
            id_prefix=id_prefix,
            segments=current_group,
            config=build_config,
        )
    )
    return turns


def find_turn_for_id(turns: list[SpeakerTurn], turn_id: str) -> SpeakerTurn:
    """Return the turn with ``turn_id`` or raise ``KeyError``."""
    for turn in turns:
        if turn.turn_id == turn_id:
            return turn
    raise KeyError(f"turn_id {turn_id!r} not found")


def map_mention_to_segment_ids(
    *,
    turn: SpeakerTurn,
    mention_text: str,
    case_insensitive: bool = True,
) -> list[str]:
    """Map a mention span in joined turn text back to source segment IDs."""
    if not turn.text or not mention_text.strip():
        return []

    haystack = turn.text
    needle = mention_text
    if case_insensitive:
        haystack = haystack.lower()
        needle = needle.lower()

    # v0: first match only when mention appears multiple times in a turn.
    start = haystack.find(needle)
    if start < 0:
        return []

    end = start + len(mention_text)
    segment_ids: list[str] = []
    for segment in turn.segments:
        overlaps = start < segment.text_end_char and end > segment.text_start_char
        if overlaps:
            segment_ids.append(segment.segment_id)
    return segment_ids
