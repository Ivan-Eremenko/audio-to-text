# AudioToText

Pet-project / research proof-of-concept for Russian meeting transcription (MLX Whisper), speaker diarization, and downstream NLP: domain entity extraction, review workflow, export, and a Django web MVP.

**Not production-ready.** Expect incomplete hardening, local-first ML tooling, and breaking changes.

## 0.2.0

- one PostgreSQL job worker for ASR, NER, entity summaries, embeddings, and meeting context;
- pgvector embeddings for entity summaries;
- project entity analytics;
- meeting context on the meeting page: generate, classify, export, delete, and job status;
- meeting UI: bulk rename and delete, upload and export, job status, Russian UI strings, clearer local LLM errors.

The project is still an MVP: a local research prototype, not a production system.


## What it does

1. Transcribe Russian meeting audio/video (ASR) and split speakers with timestamps.
2. Import transcripts into a Django web app (upload audio or import JSON/Telemost TXT).
3. Extract domain entities with an LLM writer (methods, metrics, processes — not classic PER/ORG/LOC).
4. Review mentions, identify speakers, and export datasets for evaluation.
5. Experiment locally with LM Studio, optional MLflow tracing, and turn-based gold annotation utilities.

## Repository layout

```text
apps/                 # Django apps (meetings, analysis, diarization, …)
src/
  contracts/          # Pydantic schemas (transcript + NER)
  datasets/           # Loaders / gold helpers (code only; no committed data)
  ner/                # Fake NER run, LLM benchmark
  llm/                # LM Studio provider, structured output
  observability/      # AgentTrace + JSONL sink
  transcriber/        # ASR + diarization pipeline
tests/
  fixtures/           # Synthetic samples for unit tests only
docs/
  architecture/       # DB schema + ML model IDs / download links
```

Private meeting samples, gold NER files, and prediction dumps belong in a local `datasets/` directory (gitignored) or stay on a private branch — they are **not** shipped in this tree. Pretrained weights under `models/` are also gitignored — see [docs/architecture/models.md](docs/architecture/models.md).

## Models (ML pipeline)

Weights are **not** committed. Default stack:

1. **ASR** — [`valtu4a/whisper-large-v3-russian-mlx`](https://huggingface.co/valtu4a/whisper-large-v3-russian-mlx) (MLX Whisper)
2. **Diarization** — [`speechbrain/spkrec-ecapa-voxceleb`](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) + UMAP/HDBSCAN/GMM
3. **NER / summaries** — LM Studio (live default E5 → `qwen/qwen3.5-9b`; registry in `configs/ner_experiments.yaml`)

Full table, cache paths, and links: [docs/architecture/models.md](docs/architecture/models.md).

**Apple Silicon / resources:** the default Whisper path requires Apple Silicon (`mlx-whisper`). Diarization and LLM steps are memory-heavy; prefer a machine with ample unified memory when running full ASR+diarization locally. On non-Apple hosts, use the Django web MVP with imported transcripts (JSON / Telemost TXT) without the local ML stack.

## Local setup

System dependency for audio decode (used via `librosa` / audioread):

```bash
# macOS
brew install ffmpeg
# Debian/Ubuntu
# sudo apt-get install -y ffmpeg
```

Python app:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python manage.py migrate
python manage.py runserver
```

Default settings module is `audiototext.settings.base`. Optional local tooling (`django-extensions`, Django Debug Toolbar) lives in `audiototext/settings/local.py`:

```bash
export DJANGO_SETTINGS_MODULE=audiototext.settings.local
pip install -r requirements-dev.txt
python manage.py runserver
```

For a hardened deploy profile see `audiototext/settings/production.py` and the production variables in `.env.example` (`SECRET_KEY`, `ALLOWED_HOSTS`, `DATABASE_URL`, `CSRF_TRUSTED_ORIGINS`, HSTS/SSL flags).

Optional split requirements:

- `requirements-web.txt` — Django web MVP (+ HTTP LLM clients, contracts)
- `requirements-ml.txt` — ASR / diarization / MLflow (Apple Silicon for default Whisper)
- `requirements-dev.txt` — pytest + optional local Django tooling

## Common commands

### Transcribe audio (CLI)

```bash
source venv/bin/activate
python main.py data/audio/your_file.m4a
```

Output: `data/output/<stem>.json` (pipeline format) and optional `.txt`.

### Validate a local transcript JSON

```bash
python -c "
import json
from pathlib import Path
from src.contracts.transcript import MeetingTranscript
p = Path('data/output/your_file.json')  # or any pipeline JSON you have locally
t = MeetingTranscript.from_pipeline_output(json.loads(p.read_text()))
print(t.transcript_id, len(t.segments), t.diarization.speaker_count if t.diarization else None)
"
```

### Diarization / MLflow / NER experiments

For LM Studio NER benchmarks and gold helpers, put your own JSON under local `datasets/samples/` (gitignored).

**MLflow is optional** — used by the local diarization train/infer path and agent-trace sinks (`src/mlflow_tracking.py`). The Django web MVP does not require it. Local metadata lives in `db/mlflow.db` and `mlruns/` (both gitignored). Tracking URI is configured in `src/config.py` (not via a `MLFLOW_TRACKING_URI` env var). UI:

```bash
make mlflow-ui
```

### Tests

```bash
pip install -r requirements-web.txt -r requirements-dev.txt
python manage.py check
pytest -q -m "not ml"
```

## Data flow (target)

```text
ML pipeline  ->  canonical JSON  ->  Django import
Annotation in web-MVP  ->  export dataset  ->  NER evaluation
```

Database target schema: [docs/architecture/db_schema.md](docs/architecture/db_schema.md).

## What is intentionally out of scope now

- REST API, Celery/async workers
- GLiNER baseline, checker/repair agent loop
- pgvector, external SaaS integrations as a hard dependency

## License

SPDX-License-Identifier: `PolyForm-Noncommercial-1.0.0`

This software is licensed under the [PolyForm Noncommercial License 1.0.0](https://polyformproject.org/licenses/noncommercial/1.0.0). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

**Permitted** (under the license terms): noncommercial use, study, research, education, hobby forks and modifications.

**Not permitted** without a separate written agreement: commercial use by third parties.

Contact for commercial licensing: eremenkois84@gmail.com

GitHub may not show a standard license badge for PolyForm Noncommercial — that is expected.
