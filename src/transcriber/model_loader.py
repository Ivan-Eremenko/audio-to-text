from typing import Union
import numpy as np
import mlx_whisper

from src.config import WHISPER_MODEL_PATH, WHISPER_MODEL_ID, WHISPER_TRANSCRIBE_PARAMS


def get_model_path() -> str:
    """Возвращает локальный путь к модели, если снапшот скачан, иначе — HF Hub ID."""
    if WHISPER_MODEL_PATH.exists():
        return str(WHISPER_MODEL_PATH)
    return WHISPER_MODEL_ID

def transcribe_audio(audio: Union[str, np.ndarray], **kwargs) -> dict:
    """
    Транскрибирует аудиофайл или numpy-массив через MLX Whisper.

    mlx_whisper.transcribe() — единая точка входа: загрузка модели,
    инференс и возврат результата. Отдельной загрузки модели не требуется.

    Args:
        audio: Путь к аудиофайлу или numpy ndarray (float32, 16kHz моно).
        **kwargs: Переопределение параметров из WHISPER_TRANSCRIBE_PARAMS.

    Returns:
        dict с ключами "text", "segments", "language".
    """
    params = {**WHISPER_TRANSCRIBE_PARAMS, **kwargs}
    model_path = get_model_path()
    return mlx_whisper.transcribe(audio, path_or_hf_repo=model_path, **params)


if __name__ == "__main__":
    import sys
    from src.config import AUDIO_INPUT_DIR

    if len(sys.argv) > 1: # проверка, передан ли хоть один агрумент при вызове файла из command line
        path = sys.argv[1]
    else:
        # glob - заглядывает внутрь этой папки / ищем все файлы, соответствующие шаблону / возвращаем генератор (итератор) с путями к найденным файлам
        files = list(AUDIO_INPUT_DIR.glob("*.m4a")) + list(AUDIO_INPUT_DIR.glob("*.wav"))  
        if not files:
            print(f"Нет аудиофайлов в {AUDIO_INPUT_DIR}")
            sys.exit(1)
        path = str(files[0])

    result = transcribe_audio(path)
    text = result.get("text", "")
    print(text[:500] + "..." if len(text) > 500 else text)
