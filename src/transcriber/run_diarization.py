import argparse
import json
from pathlib import Path

import numpy as np

from src.config import AUDIO_INPUT_DIR, TRANSCRIPT_OUTPUT_DIR
from src.transcriber.diarization_policy import validate_diarization_cli_args
from src.transcriber.diarizer import EmbeddingWindow
from src.transcriber.diarizer import Diarizer


def _resolve_audio_path(
    transcript_json_path: Path,
    transcript_payload: dict,
    explicit_audio_path: str | None,
) -> Path:
    if explicit_audio_path:
        return Path(explicit_audio_path)

    audio_name = transcript_payload.get("audio_file")
    if audio_name:
        candidate = AUDIO_INPUT_DIR / audio_name
        if candidate.exists():
            return candidate

        json_dir_candidate = transcript_json_path.parent / audio_name
        if json_dir_candidate.exists():
            return json_dir_candidate

    raise FileNotFoundError(
        "Unable to resolve source audio path. Pass --audio-path explicitly."
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run speaker diarization in train/infer mode for transcript JSON."
    )
    parser.add_argument(
        "--transcript-json",
        required=False,
        help="Path to transcript JSON with segments.",
    )
    parser.add_argument(
        "--smoke-check",
        action="store_true",
        help="Run a lightweight wiring check without loading SpeechBrain or audio.",
    )
    parser.add_argument(
        "--mode",
        choices=["train", "infer"],
        default="train",
        help="Diarization mode. infer requires --run-id of this meeting's train run.",
    )
    parser.add_argument(
        "--audio-path",
        default=None,
        help="Optional explicit source audio path.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Explicit MLflow run_id for inference.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(TRANSCRIPT_OUTPUT_DIR),
        help="Output directory for enriched JSON and Telemost TXT.",
    )
    parser.add_argument(
        "--selection-mode",
        choices=["latest", "best"],
        default=None,
        help="Disabled. Global MLflow best/latest selection is no longer supported.",
    )
    parser.add_argument(
        "--metric-name",
        default=None,
        help="Disabled. Metric-based run selection is no longer supported.",
    )
    return parser.parse_args()


def _format_timestamp(total_seconds: float) -> str:
    seconds = max(0, int(round(total_seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _build_telemost_transcript(segments: list[dict]) -> str:
    if not segments:
        return ""

    lines: list[str] = []
    current_speaker: str | None = None
    for seg in sorted(segments, key=lambda item: float(item["start"])):
        speaker = seg.get("speaker") or "Unknown Speaker"
        if speaker != current_speaker:
            if lines:
                lines.append("")
            lines.append(f"{speaker}:")
            current_speaker = speaker
        timestamp = _format_timestamp(float(seg["start"]))
        text = str(seg.get("text", "")).strip()
        lines.append(f"[{timestamp}] {text}")

    return "\n".join(lines)


def _run_smoke_check() -> None:
    diarizer = Diarizer()
    segments = [
        {"id": 0, "start": 0.0, "end": 0.8, "text": "Короткий сегмент"},
        {"id": 1, "start": 0.8, "end": 3.2, "text": "Основной сегмент"},
        {"id": 2, "start": 3.2, "end": 7.8, "text": "Длинный сегмент"},
    ]

    diarizer._validate_input_segments(segments)
    vad_windows = diarizer._build_vad_training_windows(
        int(24.0 * diarizer.diar_cfg["sample_rate"])
    )
    if len(vad_windows) != 4:
        raise RuntimeError("Smoke check failed: unexpected VAD-grid window count.")

    asr_windows = diarizer._build_asr_segment_windows(segments)
    if len(asr_windows) != len(segments):
        raise RuntimeError("Smoke check failed: ASR segment windows were not produced.")

    fake_probs = np.tile(np.array([[0.98, 0.02]], dtype=np.float32), (len(asr_windows), 1))
    fake_hdbscan_labels = np.zeros(len(asr_windows), dtype=int)
    fake_hdbscan_labels[0] = -1
    enriched = diarizer._aggregate_predictions_to_segments(
        segments=segments,
        windows=asr_windows,
        gmm_probs=fake_probs,
        hdb_labels=fake_hdbscan_labels,
        speaker_mapping={0: "Speaker_1", 1: "Speaker_2"},
    )
    diarizer._validate_output_segments(enriched)

    telemost_text = _build_telemost_transcript(enriched)
    if "Speaker_1:" not in telemost_text:
        raise RuntimeError("Smoke check failed: Telemost text has no speaker header.")

    required_window_type = EmbeddingWindow
    print(
        "Diarization smoke check passed: "
        f"{len(enriched)} segments, {len(vad_windows)} train "
        f"{required_window_type.__name__} objects."
    )


def main() -> None:
    args = _parse_args()
    if args.smoke_check:
        _run_smoke_check()
        return

    if not args.transcript_json:
        raise ValueError("--transcript-json is required unless --smoke-check is used.")

    transcript_json_path = Path(args.transcript_json)
    payload = json.loads(transcript_json_path.read_text(encoding="utf-8"))
    segments = payload.get("segments", [])
    if not segments:
        raise ValueError("Transcript JSON has no segments to diarize.")

    audio_path = _resolve_audio_path(
        transcript_json_path=transcript_json_path,
        transcript_payload=payload,
        explicit_audio_path=args.audio_path,
    )

    validate_diarization_cli_args(
        mode=args.mode,
        run_id=args.run_id,
        selection_mode=args.selection_mode,
        metric_name=args.metric_name,
    )

    labeled_speakers = {
        segment.get("speaker") for segment in segments if segment.get("speaker")
    }
    previous_speaker_count = len(labeled_speakers) or None

    diarizer = Diarizer()
    result = diarizer.annotate(
        audio_path=audio_path,
        segments=segments,
        mode=args.mode,
        run_id=args.run_id,
        previous_speaker_count=previous_speaker_count,
    )

    enriched_payload = {**payload}
    enriched_payload["segments"] = result["segments"]
    enriched_payload["diarization"] = result["diagnostics"]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{transcript_json_path.stem}_diarized.json"
    out_json.write_text(
        json.dumps(enriched_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    telemost_text = _build_telemost_transcript(result["segments"])
    out_txt = out_dir / f"{transcript_json_path.stem}_diarized_telemost.txt"
    out_txt.write_text(telemost_text, encoding="utf-8")

    print(f"Saved diarized JSON: {out_json}")
    print(f"Saved Telemost TXT: {out_txt}")
    print(f"Diarization diagnostics: {result['diagnostics']}")


if __name__ == "__main__":
    main()

