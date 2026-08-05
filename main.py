import sys
from pathlib import Path

from src.config import AUDIO_INPUT_DIR
from src.transcriber.processor import AudioTranscriber


def main():
    if len(sys.argv) > 1:
        audio_path = Path(sys.argv[1])
    else:
        audio_files = (
            list(AUDIO_INPUT_DIR.glob("*.m4a"))
            + list(AUDIO_INPUT_DIR.glob("*.wav"))
            + list(AUDIO_INPUT_DIR.glob("*.mp3"))
            + list(AUDIO_INPUT_DIR.glob("*.webm"))
        )
        if not audio_files:
            print(f"Нет аудиофайлов в {AUDIO_INPUT_DIR}")
            sys.exit(1)
        audio_path = audio_files[0]

    transcriber = AudioTranscriber()
    result = transcriber.transcribe_file(audio_path)

    print(f"\n--- Результат ({result['duration_s']} сек, RTF {result['rtf']}) ---")
    text = result["text"]
    print(text[:1000] + "..." if len(text) > 1000 else text)


if __name__ == "__main__":
    main()
