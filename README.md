# STS-Academy-Speculative-RAG

A multilingual (Arabic / English) **Speculative RAG** question-answering system. A drafting model writes several candidate answers in parallel, each from a different subset of retrieved chunks, and a verifier model scores the drafts and selects the best-supported one. The project ships as a **FastAPI backend** and a **Streamlit frontend**, backed by **ChromaDB** (vectors), **PostgreSQL** (answer storage) and **Redis** (answer cache), and runs with a single `docker compose up`.

## Table of contents

- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Features](#features)
- [How the pipeline works](#how-the-pipeline-works)
- [Installation](#installation)
- [Configuration (.env)](#configuration-env)
- [Running the project](#running-the-project)
- [Backend API](#backend-api)
- [Evaluation and experiments](#evaluation-and-experiments)
- [Logging](#logging)

## Project structure

```
STS-Academy-Speculative-RAG/
├── src/
│   ├── logging_config.py                       # shared logging setup (writes app.log)
│   └── session3/
│       ├── App-Log-Pic/                        # screenshots of the app and its log
│       ├── chroma_db/                          # persistent vector store (created at runtime)
│       ├── pdfs/                               # every document to index (manual or uploaded from the UI)
│       ├── JSON-chat-history/
│       │   └── chat_history.json               # saved chats (created at runtime by the frontend)
│       ├── JSON-Test-cases/                    # evaluation questions and expected answers
│       │   ├── ground_truth.json
│       │   ├── cluster_comparison_ground_truth.json   # default for the standard evaluation
│       │   ├── experiment_ground_truth.json           # default for --experiment mode
│       │   ├── arabic_parquet_ground_truth.json
│       │   └── new_data_ground_truth.json
│       ├── JSON-evaluation-results/            # output of the standard evaluation
│       │   ├── eval_results.json               # per-question results
│       │   ├── eval_report.md                  # readable report with all metrics
│       │   ├── eval_trace.md                   # full step-by-step trace (chunks, clusters, subsets, drafts)
│       │   ├── eval_retrieval_trace.md         # retrieval-only trace
│       │   ├── eval_clusters_subsets.md        # saved cluster / subset analysis
│       │   └── pipeline_comparison_results.md  # saved pipeline comparison
│       ├── JSON-experiment-results/            # output of --experiment mode (one run_<timestamp>/ per run)
│       │   ├── experiment_report.md
│       │   ├── experiment_results.json
│       │   ├── experiment_cache.json
│       │   └── structured_vs_unstructured_exp/ # structured vs unstructured data experiment
│       ├── scripts/
│       │   ├── app/                            # FRONTEND (Streamlit)
│       │   │   ├── Launch.py                   # starts the Streamlit app locally
│       │   │   ├── app.py                      # chat interface
│       │   │   ├── api_client.py               # thin HTTP client: the UI talks to the backend only through this
│       │   │   └── settings.json               # saved UI settings (created at runtime)
│       │   ├── backend/                        # BACKEND (FastAPI)
│       │   │   ├── api.py                      # HTTP endpoints and startup (/ask, /documents, /health, ...)
│       │   │   ├── qa_service.py               # lookup order: Redis -> PostgreSQL -> Speculative RAG
│       │   │   ├── cache.py                    # Redis answer cache
│       │   │   ├── database.py                 # PostgreSQL storage (SQLAlchemy + psycopg 3)
│       │   │   ├── settings.py                 # backend configuration from environment variables
│       │   │   └── text_utils.py               # question normalisation and hashing
│       │   └── RAG-Engine/
│       │       ├── Speculative_RAG.py          # indexing, OCR, retrieval, clustering, drafting, verification
│       │       └── evaluate.py                 # evaluation + experiments: Speculative RAG vs plain RAG
│       └── app.log                             # application log (created at runtime)
├── .env.example                                # template for environment variables
├── .dockerignore
├── .gitignore
├── .python-version
├── Dockerfile                                  # multi-stage build: `backend` and `frontend` targets
├── docker-compose.yaml                         # backend + frontend + PostgreSQL + Redis
├── pyproject.toml                              # dependencies, split into backend / frontend groups (uv)
├── uv.lock                                     # exact dependency versions (uv)
└── README.md
```

## Architecture

```
┌────────────┐  HTTP   ┌──────────────────────────────────────────────┐
│  Frontend  │ ──────► │ Backend (FastAPI)                            │
│ (Streamlit)│ ◄────── │                                              │
│  :8501     │         │  question ─► small talk? ─► direct reply     │
└────────────┘         │            ─► Redis cache ── hit ─► answer   │
  no secrets,          │            ─► PostgreSQL ─── hit ─► answer   │
  no DB access         │            ─► Speculative RAG pipeline       │
                       │                 │                            │
                       │                 ├─► ChromaDB (vectors)       │
                       │                 └─► OpenRouter (embeddings,  │
                       │                      drafts, verifier, OCR)  │
                       └──────────────────────────────────────────────┘
                                   :8000
```

- The **frontend** only talks to the backend through `api_client.py`. It holds no API keys and has no access to the database or Redis.
- The **backend** owns the RAG engine, the vector store, PostgreSQL and Redis.
- All model calls (embeddings, drafting, verification, image OCR) go through **OpenRouter**.

## Features

### Speculative RAG engine (`Speculative_RAG.py`)

- **Multi-format ingestion:** PDF, Parquet (`.parquet`, `.pq`), CSV, JSON (including XQuAD-style files) and images (`.jpg`, `.jpeg`, `.png`).
- **Image OCR:** images are transcribed by a vision-language model (`OCR_MODEL`, falling back to the verifier model). Tesseract (English + Arabic) is a gated fallback, used only when the VLM result is not usable. Already-indexed images are re-extracted automatically when the OCR pipeline version or model changes.
- **Sentence-aware chunking:** chunks of about 1000 characters with 250 characters of overlap, split on whole sentences (Arabic punctuation included).
- **Resumable, parallel indexing:** embeddings are sent in batches (`EMBED_BATCH_SIZE`) by several workers (`EMBED_WORKERS`). Files are identified by a SHA-256 hash, so unchanged files are skipped, a changed file replaces its old chunks, and an interrupted run resumes where it stopped.
- **One multilingual index:** a single Chroma collection (`docs_multilingual`) and one multilingual embedding model serve every language. The older language-split collections (`docs`, `arabic_docs`) are dropped on startup.
- **Cross-lingual retrieval:** each question is also translated Arabic ↔ English and searched, keeping the best distance per chunk (`CROSS_LINGUAL_RETRIEVAL`, on by default). An Arabic question can therefore find an English passage and the reverse.
- **Per-document scope:** a question can be restricted to one indexed document.
- **Follow-up questions:** earlier chat turns are used to rewrite a follow-up ("what about its price?") into a standalone question before retrieval.
- **Embedding-guided overlapping subsets:** the top-k chunks are clustered with K-Means (2 clusters), then built into overlapping 4-chunk subsets by a similarity chain (see [How the pipeline works](#how-the-pipeline-works)).
- **Parallel drafting with safeguards:** per-draft timeout (`DRAFT_TIMEOUT`), retries (`DRAFT_ATTEMPTS`), configurable reasoning effort for the draft model (`DRAFT_REASONING`), and a placeholder for a draft that still fails, so one bad draft does not stop the pipeline.
- **Evidence-based verification:** the verifier scores every draft from 0 to 10 using only the supplied passages and validates each draft's cited evidence. A second **tie-break** call runs only if the top score is tied.
- **Answer language follows the question:** Arabic and English are handled by the same pipeline.
- **Simple RAG chain:** `build_rag_chain()` exposes a plain retrieval → prompt → model → parser LCEL chain for callers that want a single answer without speculative drafting.
- **Cost and token tracking:** provider-reported cost is used for chat calls when available. Embedding cost is estimated from local token counts and the configured per-million-token price.
- **Pipeline trace:** every stage (chunks, clusters, subsets, drafts, final answer) is written to the INFO log (`TRACE_PIPELINE`, `TRACE_CHUNK_CHARS`).

### Backend (`scripts/backend/`)

- **Three-level answer lookup:** Redis → PostgreSQL → Speculative RAG pipeline. A new answer is written to both PostgreSQL and Redis.
- **Question normalisation:** Unicode NFKC, case folding, whitespace collapsing and trailing-punctuation removal (including the Arabic `؟`), so trivially different phrasings share one cache entry. The SHA-256 key also includes the document scope.
- **Small-talk shortcut:** greetings and thanks in Arabic, English and German get an instant reply with no retrieval and no model call. Stretched spellings (`hiii`, `heyyy`) and one-letter typos (`helo`) are recognised.
- **Single-flight locking:** identical simultaneous questions run the pipeline once. The others wait and read the result.
- **Smart follow-up caching:** follow-ups are cached on their standalone rewrite. If the rewrite fails and the question cannot be told apart from a standalone one, it is not cached.
- **Cache invalidation:** when a document is added, replaced or deleted, the stored answers scoped to it (and to all documents) are removed from PostgreSQL and Redis.
- **Graceful degradation:** Redis is only a cache and PostgreSQL only adds persistence. If either is down, the error is logged and the app keeps answering, only slower.
- **Background indexing:** the API starts answering `/health` immediately while documents index in a background thread. `/ask` returns a clear `503` with progress until indexing is done, and `/index/status` reports it.
- **Redis cache policy:** bounded memory (256 MB), LRU eviction, entry lifetime set by `CACHE_TTL_SECONDS`.

### Streamlit app (`scripts/app/app.py`)

- Upload PDF, Parquet, CSV, JSON and image files and add them to the knowledge base, with a progress bar per file.
- List indexed documents with their chunk counts and remove any of them.
- Choose **All documents** or a single document to search in.
- Chat with saved history: new chat, recent chats, full history, delete one chat or all chats.
- Settings dialog: chunks per question (up to 20), number of drafts (2 to 5), and whether to show sources under answers.
- Each answer shows the source documents and whether it came from the cache, the database or a fresh pipeline run.

### Evaluation (`evaluate.py`)

See [Evaluation and experiments](#evaluation-and-experiments).

## How the pipeline works

1. **Rewrite** (follow-ups only): turn the question into a standalone one using recent chat turns.
2. **Retrieve:** embed the question (plus its cross-lingual translation) and fetch the top-k chunks from Chroma with their vectors and cosine distances (default k = 20, optionally restricted to one document).
3. **Cluster:** K-Means groups the retrieved chunk embeddings into 2 clusters.
4. **Build subsets:** each subset holds 4 chunks, 2 from each cluster. Within a cluster, a chain of overlapping pairs (`[A, B]`, `[B, C]`, `[C, D]`, …) starts with the most question-relevant chunk. Each next pair reuses the previous pair's second chunk and adds the unused chunk most similar to it (similarity weight 0.70, relevance as a secondary signal). This gives diverse but related evidence per draft.
5. **Draft:** a smaller, cheaper model writes one candidate answer per subset, in parallel.
6. **Verify:** a stronger model scores all drafts against the evidence. The highest score wins, with a tie-break call only when needed.
7. **Answer:** the winning draft is returned with the list of source documents.

## Installation

### 1. Requirements

- [Docker](https://docs.docker.com/get-docker/) with Docker Compose (recommended way to run everything)
- An [OpenRouter](https://openrouter.ai/) API key (embeddings, drafting, verification and OCR all use it)

To run without Docker you also need:

- [uv](https://docs.astral.sh/uv/) (manages virtual environments and Python versions)
- Python 3.14 (see `.python-version`)
- PostgreSQL and Redis (optional locally, because the backend degrades gracefully without them)
- Tesseract with the `eng` and `ara` language packs (only for the OCR fallback)

Install `uv` if you do not have it:

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

On Windows:

```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Get the project

```bash
git clone <repo-url>
cd STS-Academy-Speculative-RAG
```

### 3. Set up your `.env` file

From the repository root:

```bash
cp .env.example .env
```

Then fill in the values described in [Configuration](#configuration-env). Never commit `.env` files to git.

### 4. Add your documents

Put your files in `src/session3/pdfs/`, or upload them later from the app's sidebar. Everything in that folder is indexed when the backend starts.

## Configuration (.env)

### Required

| Variable | Purpose |
| --- | --- |
| `OPENROUTER_API_KEY` | OpenRouter key used for embeddings |
| `OPENROUTER_MODEL` | **Multilingual** embedding model (one model for every language) |
| `DRAFT_MODEL` | Drafting model (default `qwen/qwen3.5-9b`) |
| `api-key` | OpenRouter key used for drafting and verification |
| `model` | Verifier model id; also the default OCR model |

The backend stops at startup with a clear error if one of these is missing.

### Database and cache

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | PostgreSQL URL for running locally, e.g. `postgresql+psycopg://user:pass@localhost:5432/dbname` |
| `REDIS_URL` | Redis URL for running locally, e.g. `redis://localhost:6379/0` |
| `DOCKER_DATABASE_URL` | Same as `DATABASE_URL`, but with host `postgres` (used by Docker Compose) |
| `DOCKER_REDIS_URL` | Same as `REDIS_URL`, but with host `redis` (used by Docker Compose) |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | Credentials for the PostgreSQL **container** (the app itself only reads the URLs) |
| `POSTGRES_PORT` | Host port for PostgreSQL (default `5432`, bound to loopback only) |
| `CACHE_TTL_SECONDS` | Lifetime of a cached answer (default `3600`) |
| `LOG_TEXT_MAX_CHARS` | Questions and answers in the log are cut to this length (default `2000`) |

### Optional tuning

| Variable | Default | Purpose |
| --- | --- | --- |
| `DRAFT_REASONING` | `off` | `default`, `off`, `minimal`, `low`, `medium` or `high` (draft model only) |
| `DRAFT_TIMEOUT` / `DRAFT_ATTEMPTS` / `DRAFT_MAX_TOKENS` | `120` / `2` / `0` | Per-draft timeout (s), tries per draft, token cap (`0` = no cap) |
| `SHORT_TASK_TIMEOUT` / `SHORT_TASK_ATTEMPTS` | `45` / `2` | Query translation and follow-up rewrite calls |
| `VERIFY_MIN_INTERVAL` | `0` | Minimum seconds between verifier calls (rate-limit pacing) |
| `CROSS_LINGUAL_RETRIEVAL` | `1` | Also search with the translated question |
| `EMBED_BATCH_SIZE` / `EMBED_WORKERS` | `64` / `4` | Embedding batch size and parallel requests |
| `OCR_MODEL` | value of `model` | Vision-capable model for image OCR |
| `OCR_MAX_SIDE` / `OCR_TIMEOUT` | `2000` / `90` | Image size sent to the OCR model (px) and request timeout (s) |
| `OCR_FALLBACK_LANGS` / `OCR_MIN_CONFIDENCE` | `eng` / `60` | Tesseract fallback languages (e.g. `eng+ara`) and minimum confidence |
| `TRACE_PIPELINE` / `TRACE_CHUNK_CHARS` | `1` / `0` | Log the full pipeline trace; clip chunks to N characters (`0` = full text) |
| `OPENROUTER_INPUT_PRICE_PER_M`, `OPENROUTER_OUTPUT_PRICE_PER_M`, `DRAFT_OPENROUTER_INPUT_PRICE_PER_M`, `DRAFT_OPENROUTER_OUTPUT_PRICE_PER_M`, `EMBEDDING_INPUT_PRICE_PER_M` | see code | Per-million-token prices used for cost estimates |
| `BACKEND_URL` | `http://localhost:8000` | Where the frontend finds the backend (set automatically in Docker) |

## Running the project

### Option A: Docker Compose (recommended)

From the repository root:

```bash
docker compose up --build
```

This starts four services on a private network:

| Service | Port | Notes |
| --- | --- | --- |
| `frontend` | `8501` | Streamlit UI. Has no secrets and no database access. |
| `backend` | `8000` | FastAPI. Waits for healthy PostgreSQL and Redis; first start may embed your documents (health-check start period is 120 s). |
| `postgres` | `127.0.0.1:5432` | PostgreSQL 17, reachable from the host on loopback only |
| `redis` | none | Redis 7, reachable only inside the Docker network |

Open `http://localhost:8501`. Named volumes keep the vector index, uploaded documents, chat history, PostgreSQL data and Redis snapshots across rebuilds. The two images are built from the `backend` and `frontend` targets of the same `Dockerfile`, each with only its own dependency group, and both run as a non-root user.

Useful commands:

```bash
docker compose logs -f backend      # pipeline trace and cache hits/misses
docker compose down                 # stop (data is kept)
docker compose down -v              # stop and delete all stored data
```

### Option B: Run locally with uv

Install the dependencies (backend and frontend groups from `pyproject.toml`):

```bash
uv sync --all-groups
```

Run all commands from inside `src/session3`:

```bash
cd src/session3
```

1. **Start PostgreSQL and Redis** (optional, but needed for persistence and caching). Either use your own, or start only those two services from Compose (from the repository root: `docker compose up postgres redis`), and point `DATABASE_URL` and `REDIS_URL` at them.

2. **Start the backend:**

   ```bash
   uv run uvicorn api:app --app-dir scripts/backend --host 0.0.0.0 --port 8000
   ```

3. **Start the frontend** in a second terminal:

   ```bash
   uv run python scripts/app/Launch.py
   ```

   Or start Streamlit directly:

   ```bash
   uv run streamlit run scripts/app/app.py
   ```

   With `Launch.py`, use `--port 8502` to change the port, or `--headless` to skip opening a browser tab. With Streamlit directly, use `--server.port 8502`.

Open the local URL shown in the terminal (typically `http://localhost:8501`), upload documents in the sidebar, click **Add to knowledge base**, and ask questions in the chat box.

### Ask questions from the terminal

Without the API or the UI, the engine has its own command-line loop:

```bash
uv run python scripts/RAG-Engine/Speculative_RAG.py
```

It builds the index, then answers questions with chat memory for follow-ups. Type `exit` to quit. This path does not use Redis or PostgreSQL.

To use the simple LCEL chain from Python:

```python
from Speculative_RAG import build_rag_chain

usage = {}
chain = build_rag_chain(k=8, token_tracker=usage)
answer = chain.invoke({"question": "What does the document say?"})
print(usage)
```

## Backend API

Interactive docs are served by FastAPI at `http://localhost:8000/docs`.

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness plus PostgreSQL, Redis and index status. A dead Redis or PostgreSQL does not fail the probe. |
| `GET` | `/index/status` | Background indexing progress: `state` (`idle`, `indexing`, `ready`, `error`), current document, `done` / `total` chunks |
| `POST` | `/ask` | Ask a question. Body: `question`, optional `history`, `document`, `top_k` (1 to 20), `n_subsets` (2 to 5). Returns `answer`, `source` and `documents`. Returns `503` while indexing. |
| `GET` | `/documents` | Indexed documents with chunk counts |
| `POST` | `/documents` | Upload and index a PDF, Parquet, CSV, JSON, JPG or PNG file |
| `DELETE` | `/documents/{name}` | Remove a document and invalidate the answers that depended on it |

The `source` field of an answer tells you where it came from: `redis`, `postgresql`, `speculative_rag` (fresh pipeline run) or `direct` (small talk).

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What does the document say about X?", "top_k": 20, "n_subsets": 5}'
```

## Evaluation and experiments

`evaluate.py` benchmarks Speculative RAG against a plain RAG baseline (all chunks in one prompt, one model call). It has two modes, selected by the flags you pass. Run it from `src/session3`.

### Standard evaluation

```bash
uv run python scripts/RAG-Engine/evaluate.py
```

Reads `JSON-Test-cases/cluster_comparison_ground_truth.json` by default and writes to `JSON-evaluation-results/`:

- `eval_results.json`: per-question details
- `eval_report.md`: readable report with all metrics
- `eval_trace.md`: full trace of every step (chunks, clusters, subsets, drafts)
- `eval_retrieval_trace.md`: retrieval-only trace

Metrics:

- **Retrieval:** hit rate at several cutoffs, MRR, and subset coverage (did the answer survive into some subset).
- **Drafting:** oracle accuracy (at least one draft is correct).
- **Verification:** final accuracy when a correct draft existed.
- **End-to-end:** Speculative RAG vs baseline accuracy, concept recall and average latency.
- **Failure diagnosis:** every wrong answer is assigned to the first stage that lost it: `retrieval`, `subsets`, `drafter` or `verifier`.

| Flag | Meaning |
| --- | --- |
| `--k N` | Chunks to retrieve (default 20) |
| `--clusters 2` | Number of K-Means clusters (only 2 is supported by the subset builder) |
| `--ground-truth PATH` | Use a different test-case file |
| `--ids E01 H02` | Run only these question ids |
| `--levels easy medium hard` | Run only these difficulty levels |
| `--limit N` | Run only the first N selected questions |
| `--subsets-only` | Build clusters and subsets but make no LLM calls |
| `--quiet` | Turn off the step-by-step trace |
| `--chunk-chars N` | Clip each chunk to N characters in the terminal (the saved trace keeps the full text) |

### Experiment mode

Any of `--experiment`, `--out-dir`, `--subsets`, `--data-types`, `--categories`, `--retrieval-only` or `--skip-index` switches to experiment mode:

```bash
uv run python scripts/RAG-Engine/evaluate.py --experiment
uv run python scripts/RAG-Engine/evaluate.py --experiment --data-types structured --retrieval-only --skip-index
```

It reads `JSON-Test-cases/experiment_ground_truth.json` by default and creates a new folder `JSON-experiment-results/run_<timestamp>/` containing `report.md`, `results.json`, `per_question.csv` and `ground_truth_used.json`. Answers are scored with strict and lenient phrase matching that is aware of Arabic (diacritics, alef forms, Arabic-Indic digits, number formats), plus token precision / recall / F1 and Wilson confidence intervals. The report breaks results down by data type (structured / unstructured), category, difficulty level and question / document language pair (cross-language).

Additional flags: `--data-types structured unstructured`, `--categories ...`, `--retrieval-only` (no drafting or verification), `--skip-index` (do not rebuild the index first), `--subsets N`, `--out-dir PATH`.

### Test-case format

Each test case is an object in a JSON list. `ground_truth` can be a string or a list of acceptable phrasings:

```json
[
  {
    "id": "E01",
    "question": "Which model was used for X?",
    "ground_truth": ["Model A", "Model-A"],
    "level": "easy",
    "source": "my_document.pdf"
  }
]
```

Optional fields such as `topic`, `category`, `question_language`, `doc_language`, `cross_language` and `data_type` enable the per-group breakdowns in the reports. Concept groups can be used when an answer needs several facts to be correct. Check the existing files in `JSON-Test-cases/` for the full shape.

Verifier calls can be paced with `VERIFY_MIN_INTERVAL`, so a long test set may take a while. The run stops early with a message if the verifier is unavailable or credits are exhausted, and partial results are saved after every question.

## Logging

`logging_config.py` is called once at the top of each entry point and writes everything (DEBUG and above) to `src/session3/app.log` with a timestamp, level and logger name (`app`, `rag`, `evaluate`, `launch`, `backend.api`, `backend.qa`, `backend.cache`, `backend.database`). Noisy libraries such as `httpx` and `chromadb` are limited to warnings.

Useful log markers: `[QA]` (request flow), `[CACHE] Redis HIT/MISS/STORE`, `[DB] PostgreSQL HIT/MISS/STORE`, and `[STAGE n/4: ...]` (pipeline stages).

```bash
tail -f src/session3/app.log        # local run
docker compose logs -f backend      # Docker
```

`app.log` is created automatically the first time any entry point runs. In Docker it is bind-mounted from `./src/session3/app.log`.
