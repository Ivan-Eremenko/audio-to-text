__all__ = ["transcribe_audio", "AudioTranscriber", "Diarizer"]


def __getattr__(name: str):
    if name == "transcribe_audio":
        from src.transcriber.model_loader import transcribe_audio

        return transcribe_audio
    if name == "AudioTranscriber":
        from src.transcriber.processor import AudioTranscriber

        return AudioTranscriber
    if name == "Diarizer":
        from src.transcriber.diarizer import Diarizer

        return Diarizer
    raise AttributeError(f"module 'src.transcriber' has no attribute {name!r}")
