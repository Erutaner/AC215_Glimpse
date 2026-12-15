# Glimpse

**Find a photo by describing what you remember.** Search for “two people sitting on a dock at sunset,” then narrow the results with a place or a date. Glimpse also groups photos into trips, flags near-duplicates and lets you ask questions about a library.

[Watch the demo (5:12)](https://www.youtube.com/watch?v=VDFsn2jIuuI) · [Read the project story](https://harvard-iacs.github.io/AC215-Projects/projects/ac215-fall-2026/glimpse/) · [Run locally](#run-locally) · [Deployment and scaling](#deployment-and-scaling) · [Tests and coverage](#tests-and-coverage)

Harvard AC215 · Fall 2026 · Douglas Jiang, Romy Li, Wendy Wang and Ji Zhang

<p align="center">
  <img src="docs/screenshots/app/library-desktop-light.png" width="49%" alt="The personal library with trips and albums">
  <img src="docs/screenshots/ms4/demo-search-live-results.png" width="49%" alt="Ranked results from a local indexed search">
</p>

## Try a search

The [hosted demo](http://34.29.170.208) runs on demand. When the cluster is stopped, use the video or run the app locally. The public demo is shared and uses HTTP. Use sample images only.

| Choose in the search box | Try | What happens |
|---|---|---|
| **Personal library** (default) | “a dog on a beach” | CLIP ViT-B/32 ranks photos using ChromaDB. PostgreSQL holds dates, places and albums. With an LLM configured, the planner can turn time and place clues into filters. |
| **Indexed demo collection** | “a book about CEOs sitting on a box” | Fine-tuned SigLIP ViT-B/16 maps the query into the same space as the indexed photos. FAISS searches the HNSW graph and returns ranked images. Captions appear for reference after ranking. |

The hosted release searched **312,479 indexed photos** and had **937 personal-library photos**. Local Compose starts with a smaller **30,119-photo** demo index. Uploading a photo updates the personal library only.

## Run locally

Install Git and Docker Desktop or Docker Engine with Compose v2. Allow internet access for the first build and model downloads. Plan for roughly 20 GB of free disk space and 15–30 minutes on first launch. CPU search works without cloud credentials. The optional assistant needs a [configured language model](docs/llm-setup.md).

Clone the repository, then run the remaining commands from its root.

```bash
git clone --branch main https://github.com/Erutaner/AC215_Glimpse.git
cd AC215_Glimpse
```

Create the local configuration once. In Bash, run the following commands.

```bash
[ -f .env ] || cp .env.example .env
mkdir -p secrets
```

The equivalent setup in Windows PowerShell is below.

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
New-Item -ItemType Directory -Force secrets | Out-Null
```

For a credential-free run, set `GCP_PROJECT_ID=` in `.env`, keep `GCS_BUCKET=glimpse-512102-data` for the public sample library, and keep `SECRETS_DIR=./secrets` with an empty directory. Keep keys and local configuration out of Git.

```bash
docker compose up --build -d
docker compose ps
docker compose logs --tail=100 search-service data-processor frontend
```

The frontend waits for both backends. Once healthy, open [Glimpse](http://localhost:3000) or the [example indexed search](http://localhost:3000/#/search?q=a%20book%20about%20CEOs%20sitting%20on%20a%20box&collection=demo). API documentation is available for the [personal library](http://localhost:8000/docs) and [indexed search](http://localhost:8090/docs). Use `docker compose stop` to retain local data and `docker compose start` to resume.

To reproduce the larger collection, set the following in `.env` and run `docker compose up -d search-service`. The larger bundle downloads about 1.6 GB. Allow extra Docker memory for the encoder and index.

```dotenv
SEARCH_INDEX_URI=https://storage.googleapis.com/glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k
```

### Trace a search

The browser sends requests through nginx. The indexed route forwards to FastAPI at `/v1/search`. The service encodes the text once and searches an in-memory index loaded at startup. The request ID appears in the results, response headers and service logs.

```bash
curl -i http://localhost:3000/api/demo/search \
  -H 'Content-Type: application/json' -H 'X-Request-ID: demo-123' \
  -d '{"query":"a book about CEOs sitting on a box","k":3}'
docker compose logs frontend search-service | grep demo-123
```

The personal-library route follows a separate path. The collector supplies sample files, and the processor extracts metadata, makes thumbnails and embeds images. The library API combines these records with search results. See the [architecture, request sequence and API contracts](docs/design/ms4-design.md).

## Retrieval results

We count a hit when a caption retrieves its original image in the top five. On the **2,196-image TextCaps development set**, LoRA fine-tuning raised SigLIP Recall@5 from **87.70% to 93.85%**. On COCO Karpathy 5K, it rose from **72.43% to 74.57%**. See the [four-model comparison, uncertainty estimates and leakage checks](src/model-finetune/README.md).

We then kept the model fixed and searched **312,479 images** using 10,973 TextCaps development captions. Exploring more paths through the graph recovered 12.19 percentage points of recall while keeping median lookup under 10 ms.

| Search method | Recall@5 | Median index lookup |
|---|---:|---:|
| HNSW, efSearch 128 | 58.77% | 0.78 ms |
| **HNSW, efSearch 2048 (deployed)** | **70.96%** | **9.97 ms** |
| Exhaustive search | 74.39% | 83.3 ms |

The [scale study](reports/ms4/scale-study/README.md) measures index lookup separately from text encoding, network transfer and rendering. The larger gallery makes retrieval harder, so these numbers answer a different question from the fine-tuning comparison.

## Deployment and scaling

The [GKE guide](src/deployment/gke/README.md) covers cluster creation, permissions, storage and rollback. The team cluster is `glimpse`, zone `us-central1-a`, project `glimpse-512102`. For an existing cluster, use Bash with authenticated gcloud, kubectl, the GKE auth plugin and project access. Running nodes and building images incur charges.

```bash
bash src/deployment/gke/cluster.sh credentials
bash src/deployment/gke/cluster.sh status
# If the cluster is stopped and you need a live session:
bash src/deployment/gke/cluster.sh start
# For a manual release from a clean checkout:
TAG=$(git rev-parse --short=7 HEAD)
bash src/deployment/gke/build.sh "$TAG"
bash src/deployment/gke/deploy.sh "$TAG"
python tools/check_demo_search.py http://34.29.170.208
```

To repeat the scaling experiment on a running cluster, run `bash src/deployment/gke/scale_demo.sh 3`. It sends searches while increasing the frontend replica count and returning it to its original value. Verify the final count with `kubectl -n glimpse get deployment frontend`. If you started the cluster, coordinate with the team and run `bash src/deployment/gke/cluster.sh stop` when finished.

| Question | Recorded evidence |
|---|---|
| Did scaling work? | [One → three → one frontend replicas](reports/ms5/gke/scale-frontend-1-3-1.txt). All 37 searches succeeded. The three pods handled 8, 11 and 11 requests during the scaled phase. |
| Did a merge deploy successfully? | [Release from main at 9e2c6ee](https://github.com/Erutaner/AC215_Glimpse/actions/runs/49332205238/job/151806487703) checked both search paths and preserved the 312,479-photo index. |
| What happened when a rollout failed? | [Release analysis](reports/ms5/release/README.md) explains a transient HTTP 500, the shutdown delay and the readiness checks added to prevent it. |
| Can a model update be reversed? | [Promotion and rollback](reports/ms5/promotion/README.md) switched between the two bundles and restored the previous one after an invalid bundle. All 99 test searches succeeded during that failed switch. |

## Model training and release

Application releases preserve the selected index. The [Vertex AI pipeline](src/ml-workflow/README.md) controls model releases separately.

1. A change to a versioned data path or training image digest in [training inputs](src/ml-workflow/training_inputs.json) on `main` triggers [retraining](.github/workflows/retrain.yml). The workflow submits a Vertex job. Its completion status is tracked in Vertex.
2. The pipeline validates prepared manifests and the image pack. The trainer uses those same paths, preprocesses images, tokenizes captions and fine-tunes with LoRA. Evaluation scores the candidate on TextCaps development and COCO Karpathy 5K.
3. To pass, TextCaps Recall@5 must at least match the reference and COCO Recall@5 may drop by at most **0.5 percentage points**. Only a passing candidate builds a new index. With deployment enabled, the pipeline switches the GKE search service to the new bundle, verifies its identity and restores the previous one on failure.

The team tested training and evaluation in a [Vertex smoke run](src/ml-workflow/README.md#ms3-smoke-run) and tested promotion and rollback separately on GKE. A single full retraining run through automatic promotion remains unverified.

## Tests and coverage

[GitHub Actions](.github/workflows/ci.yml) runs lint, ten Python test suites, frontend client tests and seven image builds. Pull requests and `main` also run a Chromium test. The HTTP integration test sends real requests through nginx to FastAPI using a six-photo fixture. App changes merged to `main` deploy after the checks pass.

The [recorded backend coverage](https://github.com/Erutaner/AC215_Glimpse/actions/runs/49332205238/job/151805019600) was **78.8%** (3,442 of 4,368 lines across six services). CI enforces a 70% aggregate floor. The [testing guide](docs/testing.md) lists uncovered functions and modules, test commands and coverage artifacts.

Use Python 3.12 to check a running local stack from the repository root.

```bash
python tools/check_demo_search.py http://localhost:3000 --expect-count 30119
```

For the larger bundle use `--expect-count 312479`. The [check](docs/ms5/demo-search.md) verifies three ranked results, request tracing and HTTP 422 for an invalid result count. It does not write feedback. To compile and test the ML pipeline without a GPU or cloud job, run `cd src/ml-workflow` followed by `uv run --group dev pytest -q`.

## Known limitations

- The hosted demo has a shared library and no private user accounts. Use a local deployment for personal photos.
- The library uses a single-node disk. Scaling the frontend distributes requests but leaves the search index on one replica. A node failure interrupts service until recovery.
- Approximate search trades some recall for speed. Similarity scores indicate relative match quality and have no probability interpretation. Dates and location filters depend on available metadata.
- The personal library works without an LLM, but the assistant and advanced query planning need a provider. The MCP service runs locally only.

## Data and credits

The sample library uses Unsplash Lite photos with photographer attribution and simulated dates and locations. The research collection uses [TextCaps](https://textvqa.org/textcaps/) and [COCO](https://cocodataset.org/). See [data preparation and training](src/model-finetune/README.md), [baseline experiments](src/model-training/experiments/REPORT.md) and the [earlier milestone records](https://github.com/Erutaner/AC215_Glimpse/blob/9e2c6ee8801dbee5d9aaa4c1074b221e9a4701fb/README.md). The project started from the [AC215 project template](https://github.com/dlops-io/project-setup-template).
