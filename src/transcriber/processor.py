import gc
import json
import time
from pathlib import Path
from typing import Union

import librosa
import mlx.core as mx
import numpy as np

from src.config import (
    CHUNK_CONFIG,
    DIARIZATION_CONFIG,
    TRANSCRIPT_OUTPUT_DIR,
    WHISPER_MODEL_ID,
)
from src.transcriber.model_loader import transcribe_audio
from src.transcriber.diarizer import Diarizer
from src.transcriber.diarization_policy import DiarizationPolicyError

SAMPLE_RATE = 16_000


class AudioTranscriber:
    """
    Production-ready pipeline транскрибации:
    загрузка аудио → оценка длительности → чанкование (при необходимости) →
    транскрибация → склейка результатов → сохранение (txt + json).
    """

    def __init__(
        self,
        chunk_length_s: int | None = None,
        overlap_s: int | None = None,
        enable_diarization: bool | None = None,
        diarization_mode: str | None = None,
        diarization_run_id: str | None = None,
        diarization_meeting_id: str | None = None,
        previous_speaker_count: int | None = None,
    ):
        self.chunk_length_s = chunk_length_s or CHUNK_CONFIG["chunk_length_s"]
        self.overlap_s = overlap_s or CHUNK_CONFIG["overlap_s"]
        self.enable_diarization = (
            DIARIZATION_CONFIG["enabled_by_default"]
            if enable_diarization is None
            else enable_diarization
        )
        self.diarization_mode = diarization_mode or DIARIZATION_CONFIG["mode"]
        self.diarization_run_id = diarization_run_id
        self.diarization_meeting_id = diarization_meeting_id
        self.previous_speaker_count = previous_speaker_count
        self.diarizer = Diarizer() if self.enable_diarization else None

    # ------------------------------------------------------------------
    # Загрузка аудио
    # ------------------------------------------------------------------

    def load_audio(self, audio_path: Union[str, Path]) -> tuple[np.ndarray, float]:
        """Загружает аудиофайл произвольного формата, ресемплирует до 16 kHz моно."""
        samples, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        duration_s = len(samples) / SAMPLE_RATE
        return samples, duration_s

    # ------------------------------------------------------------------
    # Чанкование
    # ------------------------------------------------------------------

    def _needs_chunking(self, duration_s: float) -> bool:
        return duration_s > self.chunk_length_s

    def _split_into_chunks(
        self, samples: np.ndarray
    ) -> list[tuple[np.ndarray, float]]:
        """
        Разбивает аудио на перекрывающиеся чанки.

        Returns:
            Список кортежей (chunk_samples, offset_s), где offset_s —
            начало чанка в секундах относительно исходного аудио.
        """
        chunk_len = self.chunk_length_s * SAMPLE_RATE
        overlap_len = self.overlap_s * SAMPLE_RATE
        step = chunk_len - overlap_len

        chunks: list[tuple[np.ndarray, float]] = []
        pos = 0
        while pos < len(samples):
            end = min(pos + chunk_len, len(samples))
            chunks.append((samples[pos:end], pos / SAMPLE_RATE))
            if end == len(samples):
                break
            pos += step

        return chunks

    # ------------------------------------------------------------------
    # Транскрибация одного чанка
    # ------------------------------------------------------------------

    def _transcribe_chunk(self, chunk: np.ndarray, **whisper_kwargs) -> dict:
        """Транскрибирует чанк напрямую из памяти (numpy ndarray) через MLX Whisper."""
        return transcribe_audio(chunk, **whisper_kwargs)

    # ------------------------------------------------------------------
    # Склейка результатов чанков
    # ------------------------------------------------------------------

    def _merge_chunk_results(
        self, chunk_results: list[tuple[dict, float]]
    ) -> list[dict]:
        """
        Объединяет сегменты из нескольких чанков:
        - корректирует временные метки (start/end += offset);
        - устраняет дубликаты в зонах перекрытия: из чанка i отбрасываются
          сегменты, начинающиеся в overlap-зоне на конце чанка.
        """
        merged: list[dict] = []

        for i, (result, offset_s) in enumerate(chunk_results):
            segments = result.get("segments", []) # там лежит список словарей с описанием каждого сегмента чанка
            is_last = i == len(chunk_results) - 1
            cutoff = (
                self.chunk_length_s - self.overlap_s if not is_last else float("inf")
            )

            for seg in segments:
                if seg["start"] >= cutoff:
                    continue

                entry = {
                    "id": len(merged),
                    "start": round(seg["start"] + offset_s, 3),
                    "end": round(seg["end"] + offset_s, 3),
                    "text": seg["text"],
                }
                if "words" in seg and seg["words"]:
                    entry["words"] = [
                        {
                            "word": w["word"],
                            "start": round(w["start"] + offset_s, 3),
                            "end": round(w["end"] + offset_s, 3),
                        }
                        for w in seg["words"]
                    ]
                merged.append(entry)

        return merged

    # ------------------------------------------------------------------
    # Нормализация сегментов (без чанкования)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_segments(raw_segments: list[dict]) -> list[dict]:
        """Приводит сегменты к единому формату вывода."""
        normalized: list[dict] = []
        for idx, seg in enumerate(raw_segments):
            entry = {
                "id": idx,
                "start": round(seg["start"], 3),
                "end": round(seg["end"], 3),
                "text": seg["text"],
            }
            if "words" in seg and seg["words"]:
                entry["words"] = [
                    {
                        "word": w["word"],
                        "start": round(w["start"], 3),
                        "end": round(w["end"], 3),
                    }
                    for w in seg["words"]
                ]
            normalized.append(entry)
        return normalized

    # ------------------------------------------------------------------
    # Сохранение результатов
    # ------------------------------------------------------------------

    @staticmethod
    def _save_txt(text: str, path: Path) -> None:
        path.write_text(text, encoding="utf-8")

    @staticmethod
    def _save_json(output: dict, path: Path) -> None:
        path.write_text(
            json.dumps(output, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _format_timestamp(total_seconds: float) -> str:
        seconds = max(0, int(round(total_seconds)))
        hours, remainder = divmod(seconds, 3600)
        minutes, secs = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def _build_telemost_transcript(self, segments: list[dict]) -> str:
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
            timestamp = self._format_timestamp(float(seg["start"]))
            text = str(seg.get("text", "")).strip()
            lines.append(f"[{timestamp}] {text}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Основной pipeline
    # ------------------------------------------------------------------

    def transcribe_file(
        self,
        audio_path: Union[str, Path],
        save_txt: bool = True,
        save_json: bool = True,
        save_telemost_txt: bool = True,
        output_dir: Union[str, Path] | None = None,
        **whisper_kwargs,
    ) -> dict:
        """
        Полный цикл транскрибации:
        загрузка → чанкование (при необходимости) → транскрибация →
        склейка → сохранение (txt, json).

        Args:
            audio_path: Путь к аудиофайлу (.wav, .m4a, .mp3, .webm).
            save_txt: Сохранить plain-text результат.
            save_json: Сохранить JSON с временными метками.
            save_telemost_txt: Сохранить Telemost-style текст с разбивкой по спикерам.
            output_dir: Директория для результатов (по умолчанию — из config).
            **whisper_kwargs: Дополнительные параметры для mlx_whisper.transcribe().

        Returns:
            dict с метаданными и результатами транскрибации.
        """
        audio_path = Path(audio_path)
        out_dir = Path(output_dir) if output_dir else TRANSCRIPT_OUTPUT_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        start_time = time.time()

        print(f"Загрузка аудио: {audio_path.name}...")
        samples, duration_s = self.load_audio(audio_path)
        print(
            f"Длительность: {duration_s:.1f} сек "
            f"({duration_s / 60:.1f} мин)"
        )

        if self._needs_chunking(duration_s):
            segments = self._transcribe_chunked(samples, **whisper_kwargs)
        else:
            segments = self._transcribe_whole(audio_path, **whisper_kwargs)

        full_text = " ".join(seg["text"].strip() for seg in segments)
        transcription_time_s = time.time() - start_time
        rtf = transcription_time_s / duration_s if duration_s > 0 else 0

        minutes, seconds = divmod(int(transcription_time_s), 60)
        print(
            f"Транскрибация завершена за {minutes:02d}:{seconds:02d} "
            f"(RTF: {rtf:.2f})"
        )

        output = {
            "audio_file": audio_path.name,
            "model": WHISPER_MODEL_ID,
            "duration_s": round(duration_s, 1),
            "transcription_time_s": round(transcription_time_s, 1),
            "rtf": round(rtf, 3),
            "text": full_text,
            "segments": segments,
        }

        if self.enable_diarization and self.diarizer is not None:
            print(f"Запуск диаризации (mode={self.diarization_mode})...")
            try:
                diarization_result = self.diarizer.annotate(
                    audio_path=audio_path,
                    segments=output["segments"],
                    mode=self.diarization_mode,
                    run_id=self.diarization_run_id,
                    meeting_id=self.diarization_meeting_id,
                    previous_speaker_count=self.previous_speaker_count,
                )
                output["segments"] = diarization_result["segments"]
                output["diarization"] = diarization_result["diagnostics"]
                print(
                    "Диаризация завершена. "
                    f"run_id={output['diarization'].get('run_id')}"
                )
            except Exception as exc:
                failed_run_id = self.diarization_run_id
                if isinstance(exc, DiarizationPolicyError) and exc.run_id:
                    failed_run_id = exc.run_id
                output["diarization"] = {
                    "mode": self.diarization_mode,
                    "status": "failed",
                    "error": str(exc),
                    "run_id": failed_run_id,
                }
                print(f"Диаризация пропущена из-за ошибки: {exc}")

        if save_txt:
            txt_path = out_dir / f"{audio_path.stem}.txt"
            self._save_txt(full_text, txt_path)
            print(f"Текст сохранён: {txt_path}")

        if save_json:
            json_path = out_dir / f"{audio_path.stem}.json"
            self._save_json(output, json_path)
            print(f"JSON сохранён: {json_path}")

        diarization_ok = output.get("diarization", {}).get("status") != "failed"
        if (
            save_telemost_txt
            and self.enable_diarization
            and diarization_ok
            and output["segments"]
        ):
            telemost_txt = self._build_telemost_transcript(output["segments"])
            telemost_path = out_dir / f"{audio_path.stem}_telemost.txt"
            self._save_txt(telemost_txt, telemost_path)
            print(f"Telemost TXT сохранён: {telemost_path}")

        return output

    # ------------------------------------------------------------------
    # Внутренние методы pipeline
    # ------------------------------------------------------------------

    def _transcribe_chunked(self, samples: np.ndarray, **whisper_kwargs) -> list[dict]:
        """Транскрибация длинного аудио через чанкование."""
        chunks = self._split_into_chunks(samples)
        print(
            f"Чанкование: {len(chunks)} чанков по ~{self.chunk_length_s} сек "
            f"(перекрытие {self.overlap_s} сек)"
        )
        
        chunk_results: list[tuple[dict, float]] = []
        for idx, (chunk, offset_s) in enumerate(chunks):
            print(
                f"  Транскрибация чанка {idx + 1}/{len(chunks)} "
                f"(смещение {offset_s:.0f} сек)..."
            )
            result = self._transcribe_chunk(chunk, **whisper_kwargs)
            chunk_results.append((result, offset_s))
            
            # Очистка кэша MLX (GPU/Unified Memory) и принудительный вызов сборщика мусора Python (RAM)
            mx.clear_cache()
            gc.collect()
            time.sleep(0.1)

        return self._merge_chunk_results(chunk_results)

    def _transcribe_whole(
        self, audio_path: Path, **whisper_kwargs
    ) -> list[dict]:
        """Транскрибация короткого аудио без чанкования."""
        print("Транскрибация (без чанкования)...")
        result = transcribe_audio(str(audio_path), **whisper_kwargs)
        return self._normalize_segments(result.get("segments", []))


if __name__ == "__main__":
    import sys
    from src.config import AUDIO_INPUT_DIR

    if len(sys.argv) > 1:
        test_file = sys.argv[1]
    else:
        audio_files = (
            list(AUDIO_INPUT_DIR.glob("*.m4a"))
            + list(AUDIO_INPUT_DIR.glob("*.wav"))
            + list(AUDIO_INPUT_DIR.glob("*.mp3"))
        )
        if not audio_files:
            print(f"Нет аудиофайлов в {AUDIO_INPUT_DIR}")
            sys.exit(1)
        test_file = audio_files[0]

    transcriber = AudioTranscriber()
    result = transcriber.transcribe_file(test_file)

    text = result["text"]
    print("\n--- Текст транскрибации ---")
    print(text[:1000] + "..." if len(text) > 1000 else text)
