# Glimpse: Milestone 4 design

This document describes the application as it stands in Milestone 4: what the user does,
how the pieces are deployed, which frameworks they use, how the code is organized, how data
moves from raw photos to a search result, and the HTTP contracts between the parts.
The component READMEs have the details; this page links them together.

## 1. Primary UI flow

The wireframe of the three main screens is [`docs/wireframe.svg`](../wireframe.svg) (MS2).
Screenshots of every screen are in [`docs/screenshots/app`](../screenshots/app), and the MS4
search screens are in [`docs/screenshots/ms4`](../screenshots/ms4).

![Live demo search through the local stack: ten results, 30,119 photos, Useful / Not useful votes](../screenshots/ms4/demo-search-live-vote.png)

The search box has two collections:

- **Personal library** (default): the user's own 820-photo library, searched by the
  api-service with an LLM query planner, CLIP and metadata filters.
- **Indexed demo collection** (MS4): 30,119 public photos (or 312,479 with the MS4 bundle),
  searched by the fine-tuned SigLIP model and an HNSW index in the search service.

```mermaid
flowchart LR
  A[Open localhost:3000] --> B[Type a description<br/>choose a collection]
  B -->|Personal library| C[Ranked photos with matched concepts<br/>and the planner's filters]
  C --> D[Photo dialog: details, albums,<br/>favorite, find similar]
  B -->|Indexed demo collection| E[Top 10: rank, similarity, source,<br/>reference caption, collection size]
  E --> F[Useful / Not useful<br/>on each result]
  F --> G[Vote stored with request id<br/>and index version]
  E --> H[Request ID shown under the results<br/>and in error messages]
```

## 2. Solution architecture

The same containers run in two places. Locally, `docker compose up --build` runs the whole
application on one machine. In GCP, the fine-tuned model is trained and indexed on Vertex AI,
the index bundles live on Cloud Storage, and the search API runs on Cloud Run with its logs in
Cloud Logging. The MS2 application stack also ran on one Compute Engine VM.

```mermaid
flowchart TB
  user([Browser])

  subgraph local["Local: docker compose (one machine)"]
    fe["frontend<br/>nginx: static app + proxy<br/>adds X-Request-ID"]
    api["api-service<br/>FastAPI: personal library,<br/>planner, chat"]
    search["search-service<br/>FastAPI: SigLIP text encoder<br/>+ HNSW, feedback"]
    fb[("search_feedback volume<br/>feedback.sqlite3")]
    embed["embed-service<br/>CLIP encoders"]
    proc["data-processor"]
    coll["data-collector (one-shot)"]
    pg[("Postgres")]
    chroma[("ChromaDB")]
    mcp["mcp-service"]
  end

  subgraph gcp["GCP project glimpse-512102"]
    gcs[("Cloud Storage<br/>gs://glimpse-512102-data<br/>datasets, runs, indexes/*")]
    vtrain["Vertex AI custom jobs<br/>LoRA fine-tuning (Spot T4)"]
    vindex["Vertex AI custom job<br/>build_index: embed + HNSW"]
    vpipe["Vertex AI Pipelines<br/>validate → train → eval → gate → index"]
    run["Cloud Run: glimpse-search<br/>search_service.api"]
    logging["Cloud Logging<br/>JSON request logs"]
    gemini["Vertex AI Gemini<br/>(query planner, chat)"]
    wandb["Weights & Biases"]
  end

  user -->|":3000"| fe
  fe -->|"/api/*"| api
  fe -->|"/api/demo/search, /api/demo/feedback"| search
  search --> fb
  api --> embed & pg & chroma
  api -.->|optional| gemini
  proc --> embed & pg & chroma
  coll --> proc
  mcp --> api

  vpipe --> vtrain --> gcs
  vpipe --> vindex --> gcs
  vtrain -.-> wandb
  gcs -->|"bundle download at start-up<br/>(https, public bucket)"| search
  gcs -->|bundle download at start-up| run
  run --> logging
  user -.->|"direct API calls"| run
```

| Where | What runs | How it is started |
|---|---|---|
| Laptop / VM | all containers in `docker-compose.yml`, including the search service with the MS3 30k bundle | `docker compose up --build` |
| Vertex AI | fine-tuning, index builds, the scale study, the training pipeline | `make finetune-submit`, `src/search-service/deploy/index_job.sh`, `src/ml-workflow/pipeline.py` |
| Cloud Storage | datasets, checkpoints (`runs/`), index bundles (`indexes/ms3-siglip-b16-r64-30k`, `indexes/ms4-siglip-b16-r64-312k`) | written by the jobs above |
| Cloud Run | `glimpse-search`, the same image as the local search service | `src/search-service/deploy/deploy.sh` |
| Cloud Logging | every Cloud Run request as a structured entry | automatic (stdout JSON) |

## 3. Technical architecture

| Layer | Technology | Used by |
|---|---|---|
| Frontend | vanilla ES modules, no build step; hash router; CSS variables for light and dark themes | `src/frontend-app/public` |
| Web server / gateway | nginx 1.27: static files, reverse proxy, request ids, access log | `src/frontend-app/nginx.conf` |
| APIs | FastAPI + Pydantic v2 on uvicorn | api-service, search-service, embed-service, mcp-service |
| Retrieval model | SigLIP ViT-B/16 with a rank-64 LoRA adapter merged in (open_clip, PyTorch CPU in serving) | search-service, model-finetune |
| Vector index | faiss `IndexHNSWFlat`, inner product on unit vectors | search-service |
| Personal library | CLIP ViT-B/32 (open_clip), ChromaDB, Postgres 16 | embed-service, data-processor, api-service |
| LLM | Gemini on Vertex AI (or Anthropic / OpenAI-compatible) for the query planner and chat | api-service |
| Feedback store | SQLite in a Docker volume (local) | search-service |
| Packaging | one Docker image per service; uv with committed `uv.lock` | every Python service |
| Cloud | Cloud Run, Cloud Storage, Vertex AI custom jobs and Pipelines, Cloud Logging, Artifact Registry, Cloud Build | GCP project `glimpse-512102` |
| Experiment tracking | Weights & Biases | model-finetune |
| Tests and CI | pytest + pytest-cov, FastAPI TestClient, `node --test`, Playwright, ruff, ESLint, GitHub Actions | `docs/testing.md` (PR #2) |

## 4. Code organization

```
.
├── docker-compose.yml        the whole local stack, one command
├── docker-compose.gpu.yml    hands an NVIDIA GPU to embed-service
├── Makefile                  shortcuts: up, test, finetune-*, search-*, pipeline-*
├── data/                     DVC-tracked library and evaluation data (git ignores the large folders)
├── db/init/                  Postgres schema, run on first start
├── docs/                     architecture, design (this file), screenshots, sample runs
├── reports/                  dated evaluation and scale-study reports (ms3/, ms4/)
├── scripts/                  one-off cloud scripts for MS3 evaluation and the MS4 scale study
├── tests/                    cross-service tests: frontend client tests (and e2e browser tests, PR #2)
├── tools/                    preview server for the frontend, screenshots, sample-run collection
└── src/
    ├── frontend-app/         nginx config and the static single-page app
    ├── api-service/          personal-library API: search, planner, chat, collections, duplicates
    ├── search-service/       SigLIP + HNSW search API, feedback, index builder, scale study, deploy scripts
    ├── model-deploy/         embed-service: CLIP image and text encoders over HTTP
    ├── data-collector/       builds the 820-photo library and uploads it to GCS
    ├── data-processor/       EXIF, thumbnails, hashes, embeddings, tags, duplicates, events
    ├── mcp-service/          the library tools for MCP clients
    ├── model-training/       MS2 zero-shot benchmarks and library evaluation
    ├── model-finetune/       LoRA fine-tuning on Vertex AI with W&B
    ├── glimpse-eval/         shared retrieval evaluator (metrics, bootstrap CIs, paired tests)
    ├── ml-workflow/          Vertex AI pipeline with the promotion gate
    └── deployment/           MS2 Compute Engine VM scripts
```

## 5. Data flow

From raw images to a ranked result in the browser. The left half runs offline on Vertex AI;
the right half runs on every request.

```mermaid
flowchart LR
  subgraph ingest["Ingestion"]
    tc["TextCaps train/dev/val"] --> man
    coco5k["COCO Karpathy 5K"] --> man
    coco17["COCO 2017 splits<br/>(MS4, 384-px copies)"] --> man
    man["manifests on GCS<br/>(image URL, caption, source, key)"]
  end
  subgraph train["Training (MS3)"]
    man --> ft["LoRA fine-tuning<br/>Vertex AI, W&B"] --> ckpt["merged.pt<br/>gs://…/runs/ms3-siglip-b16-r64"]
  end
  subgraph embedidx["Embedding + index"]
    ckpt --> emb["build_index<br/>image encoder, Spot T4/V100"]
    man --> emb
    emb --> hnsw["HNSW (faiss)"]
    hnsw --> bundle["index bundle on GCS<br/>index.faiss, items.jsonl,<br/>text_encoder.pt, bundle.json"]
  end
  subgraph serve["Serving"]
    bundle -->|start-up download| svc["search-service<br/>text encoder + HNSW"]
    svc -->|/v1/search JSON| ng["nginx<br/>/api/demo/search"]
    ng --> ui["frontend demo view"]
    ui -->|vote| ng2["nginx<br/>/api/demo/feedback"] --> svc
    svc --> sq[("feedback.sqlite3")]
  end
```

## 6. Runtime: one search, followed by its request id

```mermaid
sequenceDiagram
  autonumber
  participant B as Browser (demo.js / api.js)
  participant N as nginx (frontend)
  participant S as search-service
  participant L as Logs

  B->>N: POST /api/demo/search {"query": "...", "k": 10}
  N->>N: request id = incoming X-Request-ID, else $request_id
  N->>S: POST /v1/search, X-Request-ID: <id>
  S->>S: middleware: keep <id> (if it is a plain token, else a new uuid)
  S->>S: encode query (SigLIP text tower), HNSW top k
  S->>L: {"event":"request","request_id":"<id>","path":"/v1/search","status":200,"latency_ms":...,"query":...}
  S-->>N: 200 JSON {..., "request_id": "<id>"}, X-Request-ID: <id>
  N->>L: access log line ... request_id=<id>
  N-->>B: 200 JSON, X-Request-ID: <id>
  B->>B: render 10 cards, "Request ID: <id>" under the results
  B->>N: POST /api/demo/feedback {"request_id": "<id>", "image_id": ..., "vote": "up"}
  N->>S: POST /v1/feedback, X-Request-ID: <id2>
  S->>S: save vote + index name + collection version + timestamp
  S->>L: {"event":"feedback","search_request_id":"<id>","vote":"up",...}
  S-->>B: 201 {"id": 1, ...}
```

An error takes the same path. A request with `k=0` gets a 422 from the service with the
Pydantic validation detail, logged at WARNING with the same request id, and the UI shows the
message and the id. If the service cannot be reached (still loading its index, or stopped),
nginx answers 503 with a JSON `detail` and the request id.

## 7. API contracts

All browser calls go to one origin (`http://localhost:3000` locally); nginx routes them.

### Search service (through nginx at `/api/demo/*`, directly at `http://localhost:8090`, or on Cloud Run)

| Method | Browser path | Service path | Request | Response |
|---|---|---|---|---|
| POST | `/api/demo/search` | `/v1/search` | `{"query": str 1–500, "k": int 1–50 (default 10), "sources": [str] (optional)}` | 200 `SearchResponse`; 422 invalid input |
| GET | — | `/v1/search?q=&k=&source=` | query string form of the above | same |
| POST | `/api/demo/feedback` | `/v1/feedback` | `{"request_id": str, "query": str, "image_id": str, "image_url": str, "source": str, "rank": int, "vote": "up" \| "down"}` | 201 the saved vote; 422 invalid |
| GET | `/api/demo/feedback?limit=` | `/v1/feedback?limit=1–500&request_id=` | — | 200 `{"count", "totals": {"up", "down"}, "items": [...]}`, newest first |
| GET | — | `/v1/info` | — | model, checkpoint hash, index name, size and parameters |
| GET | — | `/health` | — | `{"status": "ok"}` |
| GET | — | `/docs` | — | OpenAPI UI |

Every search-service response has an `X-Request-ID` header.

Example search:

```bash
curl -s -X POST localhost:3000/api/demo/search -H 'content-type: application/json' \
  -H 'X-Request-ID: demo-123' -d '{"query":"a book about CEOs sitting on a box","k":2}'
```

```json
{
  "query": "a book about CEOs sitting on a box",
  "k": 2,
  "model": "siglip-vit-b16",
  "index": "ms3-siglip-b16-r64-30k",
  "photos_searched": 30119,
  "took": {"encode_ms": 87.24, "search_ms": 0.627, "total_ms": 87.87},
  "results": [
    {"rank": 1, "score": 0.15174, "image_id": "df80508657a52828", "source": "textcaps_train",
     "image_url": "https://storage.googleapis.com/glimpse-512102-data/datasets/textcaps/train_images/df80508657a52828.jpg",
     "caption": "Multiple copy of the book titled \"CEO Content Marketing and the Realities of Executive Blogging\"."}
  ],
  "request_id": "demo-123"
}
```

Example vote and read-back:

```bash
curl -s -X POST localhost:3000/api/demo/feedback -H 'content-type: application/json' \
  -d '{"request_id":"demo-123","query":"a book about CEOs sitting on a box","image_id":"caef3d1e97c2cf15","rank":6,"vote":"up"}'
# {"id":1,"created_at":"2026-12-01T02:44:57.110Z","request_id":"demo-123", ..., "vote":"up",
#  "index_name":"ms3-siglip-b16-r64-30k","collection_version":""}
curl -s 'localhost:3000/api/demo/feedback?limit=5'
```

`collection_version` is the bundle's `collection.version`; the MS3 bundle has none, so it is
empty, and the MS4 312k bundle records `0f0bb5b334362d7d`.

### api-service (personal library, through nginx at `/api/v1/*`, directly at `http://localhost:8000`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness |
| GET | `/api/v1/library`, `/api/v1/library/overview`, `/api/v1/ingest/status` | library summary and ingestion progress |
| GET | `/api/v1/photos`, `/api/v1/photos/{id}`, `/api/v1/photos/{id}/similar` | browse, details, nearest neighbours |
| GET | `/api/v1/photos/{id}/thumb`, `/display` | images without EXIF |
| POST, DELETE | `/api/v1/photos/upload`, `/api/v1/photos/{id}`, `/api/v1/photos/{id}/restore` | upload, trash, restore |
| POST | `/api/v1/search` | `{"query": str, "k": int, ...}` → ranked photos, matched concepts, the planner's prompts and filters |
| POST | `/api/v1/search/image` | search by an example image |
| POST | `/api/v1/query`, `/api/v1/chat`; GET `/api/v1/chat/{session}` | planner only; the assistant with tool calls and cited photos |
| GET, POST | `/api/v1/tools`, `/api/v1/tools/{name}` | the library tools (also used by mcp-service) |
| GET | `/api/v1/stats?by=` | insights charts |
| GET, POST | `/api/v1/duplicates`, `/api/v1/duplicates/{id}/resolve` | duplicate review |
| GET, POST, PATCH, DELETE | `/api/v1/collections`, `/api/v1/collections/{id}`, `/api/v1/collections/{id}/photos[/{photo}]` | trips, events, albums |
| PUT, DELETE | `/api/v1/favorites/{id}` | favorites |

Full schemas: `http://localhost:8000/docs` and [`docs/architecture.md`](../architecture.md).

## 8. Tracing a request

Locally:

```bash
# the id is in the response header, the JSON body and the UI ("Request ID: …")
docker compose logs search-service | grep '"request_id": "demo-123"'
docker compose logs frontend | grep 'request_id=demo-123'
```

On Cloud Run (`glimpse-search`), each JSON line is a structured entry, so the id is
`jsonPayload.request_id`. The deployed revision predates MS4 and still logs a random
12-character id unless the caller sends `X-Request-ID`; once this code is deployed it logs the
caller's id. Feedback entries carry the search's id as `jsonPayload.search_request_id`.

```bash
gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="glimpse-search"
  AND jsonPayload.request_id="demo-123"' --project glimpse-512102 --limit 10 \
  --format 'table(timestamp, severity, jsonPayload.path, jsonPayload.status, jsonPayload.latency_ms, jsonPayload.query)'
```

In the console: Logs Explorer, query `jsonPayload.request_id="demo-123"`, resource *Cloud Run
Revision* → `glimpse-search`.
