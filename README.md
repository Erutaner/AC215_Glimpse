# Glimpse — remember a glimpse, find the photo

**AC215 · Milestone 2 · Team Glimpse: Ji Zhang, Wendy Wang, Douglas Jiang, Romy Li**

Glimpse is a personal photo library you search by describing a moment in your own
words. No tagging, no scrolling: every photo is understood once (what is in it, when
and where it was taken), and after that a search is a single vector lookup.

| | |
|---|---|
| **Natural-language search** | "a dog on a beach", "snowy mountains in Iceland last summer" → CLIP ranks the library; time/place words become filters |
| **Photo assistant** | "What did I do on my Japan trip?" → a language model with tools searches, counts, *looks at* the photos it finds and answers with citations (multimodal RAG) |
| **Statistics & counting** | photos per year, country, camera, weekday, hour, concept; "How many dog photos did I take in 2025?" with confident vs uncertain counts |
| **Complex multimodal queries** | LLM query planning → metadata filters + CLIP concepts, executed deterministically |
| **Near-duplicate detection** | perceptual hashes + CLIP similarity + timing; the best shot is picked by sharpness, exposure and an aesthetic score |
| **Cleanup** | review groups, keep the best, remove the rest (soft delete + restore) |
| **Ingestion & organization** | EXIF, offline reverse geocoding, thumbnails without GPS, trips & events detected from time and place, albums |
| **MCP server** | the same library tools exposed to any agent over the Model Context Protocol |

<p align="center">
  <img src="docs/screenshots/app/library-desktop-light.png" width="49%" alt="Library">
  <img src="docs/screenshots/app/search-desktop-dark.png" width="49%" alt="Search results">
  <img src="docs/screenshots/app/duplicates-desktop-light.png" width="49%" alt="Duplicate cleanup">
  <img src="docs/screenshots/app/insights-desktop-dark.png" width="49%" alt="Insights">
</p>

## Run it

Prerequisites: Docker with Compose v2. A GCP service-account key is optional (needed
for the GCS upload and the Gemini-powered assistant; search works without it).

```bash
cp .env.example .env            # edit SECRETS_DIR / GCP_* if you have a key
docker compose up --build       # one command: data pipeline, then the app
# with an NVIDIA GPU:
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Then open **http://localhost:3000**. The API is at http://localhost:8000/docs, the MCP
server at http://localhost:8080/mcp.

What happens on first start (about 5 minutes on a laptop GPU, ~10 on CPU):

1. `data-collector` builds the photo library (download, EXIF, duplicates, screenshots) and uploads it to the bucket.
2. `data-processor` ingests every file: EXIF → geocode → thumbnails → hashes → quality → CLIP embeddings → concepts → Postgres + ChromaDB, then groups duplicates and detects trips. It then keeps watching the library folder, so uploads from the app are understood within seconds.
3. `api-service`, `mcp-service` and `frontend` start once the library is ready (health checks enforce the order).

Experiments (benchmarks + evaluation against ground truth, results in
[`src/model-training/experiments/REPORT.md`](src/model-training/experiments/REPORT.md)):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile eval run --rm model-training
```

## Architecture

```mermaid
flowchart LR
  subgraph Data
    GCS[(GCS bucket<br/>raw photos)]
    DVC[DVC snapshot]
  end
  subgraph Pipeline
    C[data-collector<br/>build library · EXIF · upload] --> P[data-processor<br/>ingest · geocode · hashes · quality<br/>duplicates · trips]
    P --> E[embed-service<br/>CLIP ViT-B/32 · GPU]
  end
  subgraph Stores
    PG[(Postgres<br/>metadata, groups,<br/>collections)]
    CH[(ChromaDB<br/>512-d vectors)]
  end
  subgraph App
    A[api-service<br/>FastAPI: search · query · chat<br/>stats · duplicates · collections]
    M[mcp-service<br/>MCP tools]
    F[frontend<br/>nginx + web app]
  end
  LLM[Gemini on Vertex AI<br/>planner + assistant]
  C --> GCS
  C -.-> DVC
  P --> PG & CH
  A --> PG & CH & E & LLM
  M --> A
  F --> A
```

Every box is its own container with a `Dockerfile` and a `uv` `pyproject.toml`; see
[`docs/architecture.md`](docs/architecture.md) for data flow, schema, algorithms and
the API, and each `src/<service>/README.md` for the service itself.

| Container | Role | Port |
|---|---|---|
| `postgres` | metadata, duplicate groups, collections, favorites, chat sessions | 5432 |
| `chromadb` | CLIP image vectors with filterable metadata | 8001 |
| [`embed-service`](src/model-deploy) | CLIP as a service (image + text encoders, aesthetic head); the only GPU component | 8100 |
| [`data-collector`](src/data-collector) | one-shot: builds the library from the Unsplash Lite dataset, writes real EXIF, uploads to GCS | — |
| [`data-processor`](src/data-processor) | ingestion + preprocessing + grouping; then watches for uploads | — |
| [`api-service`](src/api-service) | the application API | 8000 |
| [`mcp-service`](src/mcp-service) | library tools for agents | 8080 |
| [`frontend`](src/frontend-app) | the web app | 3000 |
| [`model-training`](src/model-training) | experiments: benchmarks, evaluation, model comparison | — |

## Data

The team does not own 2,000 personal photos, so the library is built from the
[Unsplash Lite research dataset](https://unsplash.com/data) (25k photos with camera
EXIF, GPS and keywords): 820 photos are selected to tell one person's story —
a home city and 23 trips between 2023 and 2026 — and the story is written into the
files as **real EXIF** (dates with time zones, GPS, camera, exposure, attribution).
Nothing downstream reads the collector's plan: the processor only ever sees pixels and
EXIF, exactly as it would with a phone's camera roll. The collector also plants what a
real library contains: 117 near-duplicate variants (burst frames, blur, under-exposure,
re-crops), 10 byte-identical copies and 14 synthetic screenshots, and records all of it
in `data/eval/library_manifest.csv` as ground truth for evaluation only.

- **Versioning:** `data/raw/library` and `data/eval` are tracked with DVC
  (`data/raw/library.dvc`, remote `gs://glimpse-512102-data/dvc`); the processor logs
  the snapshot hash it processed in `ingest_runs.data_version`.
- **Privacy:** GPS is parsed for geocoding and filtering, stored in Postgres and never
  returned by the API; thumbnails and display images are re-encoded without EXIF.
- **Benchmarks:** COCO Karpathy 5k test and Flickr30k 1k test (Hugging Face) are
  downloaded by the experiments container only; they never ship in the app.

## Models

| Role | Model | Why |
|---|---|---|
| Image/text embedding | CLIP ViT-B/32 (OpenAI weights, QuickGELU) via open_clip, 512-d | fast on CPU, the published zero-shot baseline; ViT-L/14 and SigLIP are compared in the experiments |
| Aesthetic score | LAION aesthetic predictor (linear head on the CLIP embedding) | picks the best of a duplicate group together with sharpness and exposure |
| Query planning | Gemini 2.5 Flash (Vertex AI, structured output) | turns "snow in Vermont last winter" into CLIP prompts + filters in ~1 s |
| Assistant | Gemini 3.8 Flash (Vertex AI, function calling, vision) | answers from tool results and the thumbnails they carry |

Zero-shot CLIP is the baseline; no training happens in MS2. The LLM is behind a
provider switch (`LLM_PROVIDER=gemini | anthropic | openai_compat`), so Claude or a
self-hosted open-weights model (vLLM/Ollama) is a configuration change.

## Milestone 2 deliverables

| Deliverable | Where |
|---|---|
| Virtual environment | GCE VM `glimpse-dev` (e2-standard-4, Ubuntu 22.04, Docker) — [screenshot](docs/screenshots/gcp-vm-instance.png); setup in [`src/deployment`](src/deployment) |
| Containerized pipeline | one `Dockerfile` + `pyproject.toml` (uv) per container, [`docker-compose.yml`](docker-compose.yml), run instructions above |
| Data versioning | DVC files in `data/`, remote on GCS; snapshot hash logged per ingest run |
| Pipeline evidence | [`docs/sample-run/`](docs/sample-run): container logs and a sample input → output for each stage |
| Baseline model + experiments | [`src/model-training`](src/model-training): zero-shot benchmarks, model comparison, library evaluation, [`REPORT.md`](src/model-training/experiments/REPORT.md) |
| Application mock-up | [wireframe](docs/wireframe.svg) and the working app in [`src/frontend-app`](src/frontend-app) ([screenshots](docs/screenshots/app)) |

## What comes next

- **MS3** — fine-tune CLIP on Vertex AI (COCO for a reproducible run, then a few hundred library photos with captions), tracked in W&B, measured with the same Recall@5 harness; Vertex AI Pipelines for ingest + embed; Cloud Run for the API.
- **MS4** — CI with GitHub Actions, backend coverage ≥ 50 %, design document.
- **MS5** — GKE with the embedding service as the autoscaled unit; load test with a bulk upload.

## Attribution

Photos are from Unsplash photographers via the Unsplash Lite dataset (research use);
each file carries the photographer's name in its EXIF `Artist`/`Copyright` fields and the
app shows it in the photo view. Course template: `dlops-io/project-setup-template`.
