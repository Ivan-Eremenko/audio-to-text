# ML pipeline models

Weights under `models/` are **not** in git (see `.gitignore`). They are downloaded or loaded on first use. Source of truth for IDs in code: [`src/config.py`](../../src/config.py) and [`configs/ner_experiments.yaml`](../../configs/ner_experiments.yaml).

## Pipeline map

| Step | Role | Model / method | Where configured | Link |
| --- | --- | --- | --- | --- |
| 1. ASR | Russian transcription | `valtu4a/whisper-large-v3-russian-mlx` (MLX Whisper) | `WHISPER_MODEL_ID` / `WHISPER_MODEL_PATH` in `src/config.py` | [Hugging Face](https://huggingface.co/valtu4a/whisper-large-v3-russian-mlx) (MLX conversion of [antony66/whisper-large-v3-russian](https://huggingface.co/antony66/whisper-large-v3-russian)) |
| 2a. Diarization embeddings | Speaker vectors (192-d) | `speechbrain/spkrec-ecapa-voxceleb` | `DIARIZATION_CONFIG["speechbrain_model_id"]` in `src/config.py` | [Hugging Face](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) |
| 2b. Diarization clustering | Group embeddings → speakers | UMAP + HDBSCAN + GMM (no pretrained NN); trained artifacts via MLflow | `CLUSTERING_CONFIG`, `MLFLOW_CONFIG` in `src/config.py` | Algorithms only; run artifacts live under local `mlruns/` (gitignored) |
| 3. NER writer | Domain entity extraction | LM Studio OpenAI-compatible API; live default experiment **E5** → `qwen/qwen3.5-9b` | `configs/ner_experiments.yaml`; overrides `NER_E*_MODEL_ID` in `.env` | Load in [LM Studio](https://lmstudio.ai/). Example packs: [Qwen3.5-9B MLX](https://huggingface.co/lmstudio-community/Qwen3.5-9B-MLX-4bit), [GGUF](https://huggingface.co/lmstudio-community/Qwen3.5-9B-GGUF). Base: [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) |
| 3b. NER history summary | Compress preceding turns for writer context | Same `model_id` as the active NER experiment | `src/ner/history_summarizer.py` | Same as step 3 |
| 4. Entity summaries | Meeting–speaker–entity reports | Any READY LM Studio model; optional `ENTITY_SUMMARY_MODEL` | `.env.example`, `apps/analysis/entity_summary_models.py` | Same LM Studio server as step 3 |
| 5. Fix names | Entity string normalization | Cursor Agent CLI (`CURSOR_AGENT_MODEL`, default `auto`) | `.env.example`, `src/llm/providers/cursor_cli_provider.py` | [Cursor Agent install](https://cursor.com/install) |

Canonicalization of entity names after NER is deterministic ([RapidFuzz](https://github.com/rapidfuzz/RapidFuzz)), not a neural model.

## Local cache layout

| Asset | Typical local path | How obtained |
| --- | --- | --- |
| Whisper MLX | `models/models--valtu4a--whisper-large-v3-russian-mlx/snapshots/<hash>/` | Auto-download via Hugging Face Hub / `mlx_whisper` on first ASR (or place snapshot under `WHISPER_MODEL_PATH`) |
| SpeechBrain ECAPA | HF cache / optional `models/speechbrain/…` | Loaded by HF id `speechbrain/spkrec-ecapa-voxceleb` on first diarization |
| Clustering artifacts | `mlruns/` + `db/mlflow.db` | Train mode of diarization; infer mode loads a selected MLflow run |
| NER / summary LLMs | LM Studio model store (outside this repo) | Download in LM Studio UI; expose at `LM_STUDIO_BASE_URL` (default `http://127.0.0.1:1234/v1`) |

Requires Apple Silicon for the default Whisper MLX path (`mlx-whisper`).

## NER experiment registry (LM Studio ids)

From [`configs/ner_experiments.yaml`](../../configs/ner_experiments.yaml):

| Experiment | LM Studio `model_id` | Notes |
| --- | --- | --- |
| E1 | `google/gemma-4-e4b` | Fast baseline |
| E2–E5 | `qwen/qwen3.5-9b` | Quality baselines; E5 = live web default (`writer-v3.3-history-context`) |

Before a live NER run: start LM Studio, load the matching model, then `curl "$LM_STUDIO_BASE_URL/models"` and confirm the id matches the yaml (or set `NER_E*_MODEL_ID`).

## Not used in the production pipeline

Not listed in `requirements*.txt` and **not** wired in `src/` / `apps/` for the current path:

- pyannote embedding / WeSpeaker (historical diarization experiments)
- `sentence-transformers` text embeddings
- direct `mlx-lm` inference (NER goes through LM Studio HTTP)
- GLiNER (explicitly out of scope)
- Gradio / Jupyter annotation UIs (removed from the public tree)
