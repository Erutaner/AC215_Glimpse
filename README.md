# Glimpse — remember a glimpse, find the photo

**AC215 · Milestone 3 · Team Glimpse: Ji Zhang, Wendy Wang, Douglas Jiang, Romy Li**

## MS4 frontend handoff

Personal-library search remains the default; the new indexed-collection UI
supports repeat searches, ordered results, captions, scores, and loading/error
states. Romy verified the new UI using the saved MS3 response (`k=3`), while
the browser requests `k=10`. The live demo proxy is still pending.
See the [frontend details](src/frontend-app/README.md),
[labeled preview screenshot](docs/screenshots/ms4/siglip-search-saved-ms3-preview.png),
and [four client tests](tests/frontend-client.test.mjs).

From the repo root: `python tools/preview_frontend.py`, then open
[the populated local preview](http://127.0.0.1:4173/#/search?q=a%20book%20about%20CEOs%20sitting%20on%20a%20box&collection=demo).
Run `node --test tests/frontend-client.test.mjs` with Node 20+. The preview uses
local stubs, not live inference; images require internet access.

- **Douglas:** connect `POST /api/demo/search` to the real `POST /v1/search`,
  verify a live query, capture the live demo, and implement user feedback.
- **Wendy:** add the client tests and a browser-level query/result assertion to CI.

Follow-up: format 422 validation arrays readably; requests already fail visibly.

**Status (Douglas, 2026-12-01):** the live route is wired. `docker compose up --build` now runs
the search service, nginx proxies `POST /api/demo/search` to `POST /v1/search` with an
`X-Request-ID`, the demo cards have *Useful* / *Not useful* votes, and 422 arrays are shown
readably. See [Run locally (MS4)](#run-locally-ms4) and the
[verification record](reports/ms4/live-demo/README.md) (live curl, log lines, votes, screenshots).

## Run locally (MS4)

One command from the repository root brings up the whole app, including the fine-tuned
search service behind the **Indexed demo collection**. No `.env` edits are needed for it: the
search service downloads the MS3 30k index bundle over public HTTPS on its first start (about
540 MB, a few minutes; the frontend waits until it is healthy).

```bash
docker compose up --build -d
```

| URL | What |
|---|---|
| http://localhost:3000 | the app; choose **Indexed demo collection** in the search box |
| http://localhost:8000/docs | api-service (personal library) OpenAPI docs |
| http://localhost:8090/docs | search-service OpenAPI docs (`/v1/search`, `/v1/feedback`, `/v1/info`) |

Through the frontend origin, nginx routes `POST /api/demo/search` to the search service's
`POST /v1/search` and `/api/demo/feedback` to `/v1/feedback`; `/api/` still goes to api-service.

**Use the MS4 312k bundle** (1.6 GB download, ~2.2 GiB RAM; the container limit is
`SEARCH_MEMORY`, default 4g):

```bash
SEARCH_INDEX_URI=https://storage.googleapis.com/glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k docker compose up -d search-service
```

**Trace a request.** nginx keeps the caller's `X-Request-ID` or creates one, sends it to the
search service, returns it in the response header and body, and writes it to its access log. The
UI shows it under the results and in error messages.

```bash
curl -si -X POST localhost:3000/api/demo/search -H 'content-type: application/json' \
  -H 'X-Request-ID: demo-123' -d '{"query":"a book about CEOs sitting on a box","k":10}'
docker compose logs search-service | grep demo-123      # JSON entry: status, latency, query, timings
docker compose logs frontend | grep request_id=demo-123  # nginx access log
```

**Feedback.** Each demo result has *Useful* / *Not useful* buttons. A vote is saved with the
search's request id, the index name, the collection version and a timestamp, in SQLite in the
`search_feedback` volume. Read it back:

```bash
curl -s 'localhost:3000/api/demo/feedback?limit=10'
```

The design (UI flow, architecture, data flow, request sequence, API contracts and tracing in
Cloud Logging) is in [docs/design/ms4-design.md](docs/design/ms4-design.md).

## MS4 scale study

The indexed collection grew from 30,119 to **312,479 unique photos**, embedded with the MS3
checkpoint. The bundle is `gs://glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k/`; the MS3
bundle is unchanged. At this size the MS3 index setting (efSearch=128) loses about 16 points of
Recall@5 on TextCaps queries, so the new bundle ships with efSearch=2048, which costs about 10 ms
per search. The 30k / 312k comparison, the append-and-retry findings and the commands to reproduce
them are in the [scale study report](reports/ms4/scale-study/README.md).

- **Douglas:** point `INDEX_URI` at the new bundle. The deployed image loads it without a code
  change, but it uses about 3.2 GiB of the 4 Gi memory limit, so raise the limit to 8 Gi.
  *Status:* locally the 312k bundle is one variable away (`SEARCH_INDEX_URI`, see
  [Run locally (MS4)](#run-locally-ms4)). The Cloud Run service has not been changed yet.
- **Wendy:** the comparison table, hardware and query sets are in the report. Exact Recall is
  lower at 312k because the task is harder (282,360 more photos to tell apart), not because the
  model changed.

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

## Milestone 3 status

The four-model full baseline comparison and MS3 evaluation workflow are recorded
in the [baseline MS3 handoff](reports/ms3/2026-11-12/publication/README.md).
Wendy Wang's shared evaluator is in `src/glimpse-eval`; Romy's preparation and
cloud-run scripts are in `scripts/ms3`. Fine-tuned comparisons, model selection,
and the near-duplicate sensitivity audit are now complete, as described below.
Dated preparation and baseline handoffs preserve historical status; this section
and the component READMEs describe the current implementation.
The [November 14 verification record](reports/ms3/2026-11-14/submission-fixes/README.md)
includes the deployment guard fix, executed tests, live response evidence, and
remaining verification limits.

### Fine-tuned model

Since that checkpoint, all four candidates were fine-tuned with LoRA on the
saved TextCaps training split, as Vertex AI custom training jobs on Spot GPUs
tracked in Weights & Biases. Code, method and every number are in
[`src/model-finetune`](src/model-finetune/README.md). The selected model is
SigLIP ViT-B/16 with a rank-64 adapter (run `ms3-siglip-b16-r64`):

| Text-to-image Recall@5 (%) | Pretrained | Fine-tuned | Change [95% CI] |
|---|---|---|---|
| TextCaps development, 2,196 images | 87.70 | 93.85 | +6.15 [+5.49, +6.83] |
| COCO Karpathy 5K, 5,000 images | 72.43 | 74.57 | +2.15 [+1.60, +2.68] |
| Official TextCaps validation, 3,166 images, selected-model evaluation | 81.84 | 90.71 | +8.87 [+8.21, +9.55] |

Official validation was also used in an earlier exploratory run; the selected-model
evaluation above should not be interpreted as the only validation access in the
project's history.

After fine-tuning, CLIP ViT-L/14 matches SigLIP on TextCaps development (93.91
against 93.85) but is 4.4 points behind on COCO and twice the size. The gain is
not specific to captions that mention text, so it shows better matching of
descriptive captions, not better reading of text in images. The near-duplicate
audit is done: 38 of the 2,196 development images and 19 of the 5,000 COCO
images are candidates, and leaving them out does not change the result.

The fine-tuned weights are at
`gs://glimpse-512102-data/runs/ms3-siglip-b16-r64/merged.pt` and load into
`glimpse-eval` with `--checkpoint`. To train it again:

```bash
make finetune-image finetune-test      # build the training image, run its 51 tests
make finetune-push                     # push it to Artifact Registry
make finetune-submit RUN=my-siglip-r64 ARGS="--model siglip-vit-b16 --batch-size 128 \
  --lora-rank 64 --lora-alpha 128 --num-workers 8 --wandb --final-eval"
```

The job trains for about 20 minutes on one Spot T4, survives preemption by
resuming from its last checkpoint, and writes weights, config, data hashes and
the before/after evaluation to `gs://glimpse-512102-data/runs/<run>/`.

The W&B project is private, so screenshots of the selected run are in the
repository ([all four](src/model-finetune/README.md#experiment-tracking)). The
development metrics by training step, where step 0 is the pretrained model:

![W&B development charts of the selected run: text-to-image median rank, Recall@5 and Recall@10](docs/screenshots/ms3/wandb-dev-metrics-1.png)

### Search API, batch indexing and pipeline (deployment)

The selected model is served and automated by three new pieces:

| What | Where | Runs on |
|---|---|---|
| Batch embedding of ~30k photos (TextCaps train/dev/val + COCO Karpathy 5K) into an HNSW index, with throughput, HNSW recall/latency and search quality at full scale | [`src/search-service`](src/search-service/README.md) (`build_index`) | Vertex AI custom job, Spot T4 |
| Search API with the fine-tuned SigLIP text encoder: `GET/POST /v1/search`, `/v1/info`, `/health`, OpenAPI docs at `/docs`; structured JSON logs | [`src/search-service`](src/search-service/README.md) (`api`) | Cloud Run (`glimpse-search`) |
| Pipeline: validate data → fine-tune → evaluate → gate (promote only if TextCaps dev R@5 improves and COCO R@5 drops ≤ 0.5) → rebuild index → optional deploy | [`src/ml-workflow`](src/ml-workflow/README.md) | Vertex AI Pipelines |

How to reproduce each part:

- **Deploy the service:** `bash src/search-service/deploy/build.sh` (Cloud Build), `bash src/search-service/deploy/index_job.sh` (index), `bash src/search-service/deploy/deploy.sh` (Cloud Run). Redeploy and rollback: [search-service README](src/search-service/README.md#build-index-deploy).
- **Run the pipeline:** `cd src/ml-workflow && uv run python pipeline.py run --smoke`. See [ml-workflow README](src/ml-workflow/README.md).
- **Call the API:** `curl -s "$URL/v1/search?q=a%20red%20double-decker%20bus&k=3"`, with `$URL` from `gcloud run services describe glimpse-search --region us-central1 --format 'value(status.url)'`. Endpoints, inputs and outputs: [API](src/search-service/README.md#api).
- **Monitoring:** what is logged and how to read it in Cloud Logging: [Monitoring](src/search-service/README.md#monitoring).
- **Tests:** `make search-test` (28 tests) and `make pipeline-test` (6 tests).

### Changes since Milestone 2

| Area | Milestone 2 | Milestone 3 |
|---|---|---|
| Evaluation | library harness in `src/model-training` | shared evaluator `src/glimpse-eval` (multi-positive metrics, bootstrap CIs, paired tests, text/no-text slices, leakage check) |
| Data | 820-photo library | TextCaps (saved seed-42 split) and COCO Karpathy 5K on GCS, versioned |
| Model | zero-shot CLIP ViT-B/32 | four baselines compared; LoRA fine-tuning on Vertex AI with W&B (`src/model-finetune`); SigLIP ViT-B/16 r64 selected |
| Serving | whole stack on one GCE VM | fine-tuned model behind a search API on Cloud Run (`src/search-service`); the MS2 app on the VM is unchanged |
| Index | ChromaDB over 961 files | HNSW index over 30,119 photos, built by a Vertex AI batch job |
| Automation | `docker compose` | Vertex AI Pipeline with a validation gate (`src/ml-workflow`) |
| Monitoring | container logs | structured request logs in Cloud Logging, Cloud Run metrics |

## Run it

Prerequisites: Docker with Compose v2. A GCP service-account key is optional (needed
for the GCS upload and the Gemini-powered assistant; search works without it).

Run from the repository root. Create `.env` only if it does not already exist.
For credential-free testing, edit it to leave `GCP_PROJECT_ID=` empty (disables
Gemini), keep `SECRETS_DIR=./secrets`, and retain
`GCS_BUCKET=glimpse-512102-data` for the public prebuilt library. The `secrets`
directory can remain empty. `.env` and `secrets/` are git-ignored. Other cloud
settings can stay as supplied; see below to configure your own credentials.

Linux/macOS:

```bash
[ -f .env ] || cp .env.example .env
mkdir -p secrets
# Edit .env as described above before starting.
docker compose up --build -d
```

PowerShell:

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force secrets | Out-Null
# Edit .env as described above before starting.
docker compose up --build -d
```

With an NVIDIA GPU (optional):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

Then open **http://localhost:3000**. The API is at http://localhost:8000/docs, the MCP
server at http://localhost:8080/mcp.

Stop without deleting data with `docker compose stop`.

### Reproducing on your own machine (teammates, TAs)

Nothing beyond Docker is required: no VM, no GPU, no cloud account.

| Need | Detail |
|---|---|
| Docker Desktop / Engine with Compose v2 | Windows, macOS (Intel or Apple Silicon) or Linux; give it ~20 GB of disk and 4 GB of RAM |
| Internet on first start | image builds (~3 GB of Python wheels) and the photo library |
| GPU | optional; add `docker-compose.gpu.yml` on an NVIDIA machine. On CPU the same stack ingests the library in ~4 minutes |
| GCP key | optional; see below |

First start takes 15–30 minutes depending on bandwidth; every later start is seconds.

What you get **without** any credentials: the complete library (the collector downloads
the team's prebuilt library from the public bucket in under a minute, byte-identical;
if that is ever unavailable it rebuilds the same library from the Unsplash dataset), search, similar photos,
statistics, duplicates and cleanup, trips and albums, upload, the MCP server. The query
planner falls back to plain CLIP search and the assistant says no language model is
configured.

To switch the planner and the assistant on, use your own credentials — a Google Cloud
project (Gemini), an Anthropic key, or a model you host yourself: see
[`docs/llm-setup.md`](docs/llm-setup.md). The team's own key is never needed.

What happens on first start (about 5 minutes on a laptop GPU, ~10 on CPU):

1. `data-collector` builds the photo library (download, EXIF, duplicates, screenshots) and uploads it to the bucket.
2. `data-processor` ingests every file: EXIF → geocode → thumbnails → hashes → quality → CLIP embeddings → concepts → Postgres + ChromaDB, then groups duplicates and detects trips. It then keeps watching the library folder, so uploads from the app are understood within seconds.
3. `api-service`, `mcp-service` and `frontend` start once the library is ready (health checks enforce the order).

Experiments (benchmarks + evaluation against ground truth, results in
[`src/model-training/experiments/REPORT.md`](src/model-training/experiments/REPORT.md)):

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile eval run --rm model-training
```

### Unit tests

Run from the repository root with Docker available. On a fresh clone, first
create `.env` and `secrets/` as above, then build the test service images:

```bash
docker compose build api-service data-processor mcp-service data-collector embed-service
```

Skip that build if these images are already current; rebuild the affected image
after changing its application code or dependencies. Tests do not require the
application stack to be running. Runtime images exclude dev dependencies and
test files, so the launcher installs the locked `dev` group in each disposable
container and mounts that service's tests read-only. It mounts no application
data or credentials. Installing missing dev packages requires internet access.

Linux/macOS with Make and a POSIX shell:

```bash
make test
```

Equivalent PowerShell procedure (no Make required):

```powershell
$services = 'api-service', 'data-processor', 'mcp-service', 'data-collector', 'embed-service'
foreach ($service in $services) {
    $sourceDir = if ($service -eq 'embed-service') { 'model-deploy' } else { $service }
    $testPath = Join-Path (Get-Location) "src/$sourceDir/tests"
    docker run --rm --env GLIMPSE_RUN_MODEL_TESTS `
        --mount "type=bind,source=$testPath,target=/app/tests,readonly" `
        --entrypoint sh "glimpse/$service" `
        -c 'uv sync --frozen --group dev --no-install-project && uv run --no-sync pytest -q -p no:cacheprovider'
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed for $service (exit $LASTEXITCODE)" }
}
```

The embedding test that loads real CLIP weights stays skipped by default. Opt in
with `GLIMPSE_RUN_MODEL_TESTS=1 make test` on Linux/macOS, or set
`$env:GLIMPSE_RUN_MODEL_TESTS = '1'` before the PowerShell loop (remove it afterward
with `Remove-Item Env:GLIMPSE_RUN_MODEL_TESTS`). These commands do not run the
model-training benchmarks or enable the evaluation profile.

## Architecture

![Glimpse architecture](docs/architecture.svg)

Every Python service is its own container with a `Dockerfile`, a `uv` `pyproject.toml` and a
committed `uv.lock` (installed with `uv sync --frozen`); the frontend container is nginx serving
static files and therefore has no Python project, and the databases are the official images. See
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
| [`search-service`](src/search-service) | fine-tuned SigLIP + HNSW search over the indexed demo collection, result feedback | 8090 |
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
  (`data/raw/library.dvc`, `data/eval.dvc`). Two remotes point at the same objects:
  `public` (default, plain HTTPS on the public bucket) so `dvc pull` restores the exact
  snapshot with no credentials in about 25 s, and `gcs` for maintainers who push
  (`dvc push -r gcs`, needs a service-account key). The processor logs the snapshot
  hash it processed in `ingest_runs.data_version`.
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

## Results (Milestone 2)

Measured by the experiments container against the ground truth the collector produced;
full tables and the method in [`src/model-training/experiments/REPORT.md`](src/model-training/experiments/REPORT.md).

| What | Result |
|---|---|
| Search, caption-style queries (150), zero-shot CLIP | Recall@1 43 % · **Recall@5 70 %** · Recall@10 77 % · 79 ms median |
| Search, natural queries written like a person (60) | Recall@5 68 % |
| Time/place queries (40): planner off → on | Recall@1 30 % → **45 %**, MRR 0.45 → 0.53 at equal Recall@5 (the planner costs ~1.2 s and can over-filter dates, which the relaxation step and MS3 soft filters address) |
| Near-duplicate detection (77 planted groups) | pair precision 0.84 · **recall 0.99** · F1 0.91 · best shot chosen correctly 88 % |
| Trips & events (23 trips) | trips-only ARI 0.60 · **purity 0.998** (events never mix trips; some trips split into days) |
| Screenshot detection (14 planted) | precision 1.0 · recall 1.0 |
| Concept counting ("how many photos of a dog") | best single threshold cosine 0.25 (F1 0.61); the API reports ≥ 0.27 as confident, 0.25–0.27 as uncertain |
| Photo assistant (11 questions with known answers) | **11 / 11 correct**, 9–30 s per answer depending on tool rounds; every answer came from tool calls, none from memory |

Relevance for search is strict (only the source photo and its burst/copies count), so the
retrieval numbers are lower bounds.

**Zero-shot benchmarks** (standard test splits, RTX 4050, text→image Recall@5):

| Model | COCO 5k | published | Flickr30k 1k | images/s |
|---|---|---|---|---|
| CLIP ViT-B/32 (deployed) | **56.0** | 56.0 | 83.5 | 31 |
| CLIP ViT-L/14 | 61.0 | 61.0 | 87.2 | 44 |
| SigLIP ViT-B/16 | **72.5** | — | 92.3 | 80 |

Our numbers reproduce the published zero-shot figures exactly, which is the check that
the pipeline is correct. SigLIP B/16 is a clear upgrade at the same cost and the first
candidate for MS3 (a configuration change for the embedding service plus a re-calibration
with the library harness). The 41.3 % Flickr figure quoted in our pitch came from a
different protocol and is corrected here.

**Live deployment:** the identical stack runs on the GCE VM — app
http://136.80.71.144:3000, API docs http://136.80.71.144:8000/docs, MCP
http://136.80.71.144:8080/mcp (CPU only; the same 961 files ingested in 213 s).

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

- **MS3:** baseline and fine-tuned comparisons, near-duplicate sensitivity analysis, selected-model evaluation, the Vertex AI workflow, and Cloud Run search service are implemented (see above). The split ZIP and all seven contained files are published at `gs://glimpse-512102-data/datasets/textcaps/splits/ms3_seed42_58e3cac9/`, verified against local sizes and MD5 checksums; ZIP SHA-256: `304fc60543a5d1fe811a61515fb0cb8e482d29f6a6ed51679e3344aec4922fc7`.
- **MS4** — CI with GitHub Actions, backend coverage ≥ 50 %, design document.
- **MS5** — GKE with the embedding service as the autoscaled unit; load test with a bulk upload.

## Attribution

Photos are from Unsplash photographers via the Unsplash Lite dataset (research use);
each file carries the photographer's name in its EXIF `Artist`/`Copyright` fields and the
app shows it in the photo view. Course template: `dlops-io/project-setup-template`.

