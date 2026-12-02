from pathlib import Path

# Базовые пути проекта
BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DB_DIR = BASE_DIR / "db"
# Единый корень файловых артефактов MLflow (метаданные — в db/mlflow.db).
MLFLOW_ARTIFACT_ROOT = BASE_DIR / "mlruns"
# Временные файлы перед log_artifact / log_artifacts (ноутбуки, скрипты).
MLFLOW_STAGING_DIR = MLFLOW_ARTIFACT_ROOT / "staging"

# Пути к данным
AUDIO_INPUT_DIR = DATA_DIR / "audio"
TRANSCRIPT_OUTPUT_DIR = DATA_DIR / "output"

# Создание необходимых директорий, если они отсутствуют
for directory in [
    MODELS_DIR,
    AUDIO_INPUT_DIR,
    TRANSCRIPT_OUTPUT_DIR,
    DB_DIR,
    MLFLOW_ARTIFACT_ROOT,
    MLFLOW_STAGING_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Конфигурация ASR-модели (MLX Whisper)
WHISPER_MODEL_ID = "valtu4a/whisper-large-v3-russian-mlx"
WHISPER_MODEL_PATH = MODELS_DIR / "models--valtu4a--whisper-large-v3-russian-mlx" / "snapshots" / "6b29ad8764aaa12c7b76cc5ac085e474068f35e4"
WHISPER_LANGUAGE = "ru"

# Специфические термины для улучшения распознавания (Prompting)
# ЭТО НЕ РАБОТАЕТ. ПРОВЕРЕНО!
# TECHNICAL_PROMPT = (
#     "LangGraph, LangSmith, smolagents, RBAC, Role-Based Access Control, "
#     "MongoDB, Markdown, Beautify JSON, PostgreSQL, OpenTelemetry, "
#     "DAX-запрос, эндпоинт, чанк, транскрибация, пайплайн, репозиторий."
# )

# Параметры транскрибации Whisper
WHISPER_TRANSCRIBE_PARAMS = {
    "language": WHISPER_LANGUAGE,
    "word_timestamps": False,
    "condition_on_previous_text": False,
    "temperature": 0,
   # "initial_prompt": TECHNICAL_PROMPT,
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.6,
    # "hallucination_silence_threshold": 2,  # Отключено, так как требует word_timestamps=True
}

# Параметры обработки длинных записей (чанкование перед подачей в Whisper)
CHUNK_CONFIG = {
    "chunk_length_s": 300,    
    "overlap_s": 5,          # Перекрытие между чанками для склейки
}

# ------------------------------------------------------------
# Diarization (Stage 3): SpeechBrain + UMAP + HDBSCAN + GMM
# ------------------------------------------------------------
DIARIZATION_CONFIG = {
    "enabled_by_default": True,
    # train -> фит модели и логирование артефактов на текущем аудио
    # infer -> только повторная аннотация той же встречи с явным run_id
    "mode": "train",
    "sample_rate": 16_000,
    "speechbrain_model_id": "speechbrain/spkrec-ecapa-voxceleb",
    "embedding_dim": 192,
    "second_speaker_threshold": 0.97,
    # Обучение повторяет экспериментальный notebook: VAD/trim + fixed audio grid.
    "vad_top_db": 30.0,
    "skip_start_sec": 10.0,
    "skip_end_sec": 30.0,
    "train_window_s": 3.0,
    "train_step_s": 6.0,
    "max_speakers": 15,
    "min_speakers": 2,
    # Fail if speaker count drops below this fraction of the last successful run.
    "speaker_count_collapse_ratio": 0.5,
    # Fail if a single cluster takes more than this share of assignments.
    "max_dominant_speaker_share": 0.90,
    # Защитные параметры для стабильности
    "min_required_segments": 2,
    "min_required_embedding_units": 3,
}

CLUSTERING_CONFIG = {
    "umap": {
        "n_neighbors": 20,
        "n_components": 2,
        "min_dist": 0.05,
        "metric": "cosine",
        "random_state": 42,
    },
    "hdbscan": {
        "min_cluster_size": 10,
        "min_samples": 5,
        "metric": "euclidean",
        "cluster_selection_method": "eom",
        "prediction_data": True,
    },
    "gmm": {
        "covariance_type": "full",
        "reg_covar": 1e-5,
        "n_init": 5,
        "max_iter": 300,
        "random_state": 42,
    },
}

MLFLOW_CONFIG = {
    "tracking_uri": f"sqlite:///{(DB_DIR / 'mlflow.db').as_posix()}",
    "artifact_root": MLFLOW_ARTIFACT_ROOT,
    "experiment_name": "speaker_diarization_stage3",
    "run_name_prefix": "speaker_diarization",
    # Infer requires an explicit run_id of the same meeting.
    # gmm_confidence_mean is logged for diagnostics only and must not select
    # models across meetings (a 2-speaker GMM can score 1.0 and beat Purchase).
    "selection_mode": "explicit",
    "metric_name": "gmm_confidence_mean",
    "metric_higher_is_better": True,
    "explicit_run_id": None,
    # MLflow artifact paths
    "artifact_subdirs": {
        "models": "models",
        "plots": "plots",
        "analysis": "analysis",
        "metadata": "metadata",
    },
}
