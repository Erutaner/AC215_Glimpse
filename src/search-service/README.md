# search-service: the fine-tuned model behind a search API (Milestone 3)

Natural-language photo search served from **Cloud Run**. A query such as
"a red double-decker bus" is embedded with the **fine-tuned SigLIP ViT-B/16**
selected in MS3 (`ms3-siglip-b16-r64`, see [`src/model-finetune`](../model-finetune/README.md))
and matched against an **HNSW index** of photo embeddings built by a
**Vertex AI batch job** over ~30k photos.

```
                      Vertex AI custom job (Spot T4)                       Cloud Run
merged.pt ──┐        ┌───────────────────────────────┐   index bundle    ┌──────────────────┐
manifests ──┴──────▶ │ search_service.build_index    │ ───────────────▶  │ search_service.api│ ◀── GET/POST /v1/search
(30k photos on GCS)  │ embed → HNSW → measure        │ gs://…/indexes/…  │ text encoder+HNSW │ ──▶ Cloud Logging
                     └───────────────────────────────┘                   └──────────────────┘
```

The two halves meet in an **index bundle**, a folder on GCS:

| File | What |
|---|---|
| `index.faiss` | HNSW graph + vectors (faiss `IndexHNSWFlat`, inner product on unit vectors = cosine) |
| `items.jsonl` | one line per photo: id, source set, public image URL, a reference caption |
| `text_encoder.pt` | the text tower of the same checkpoint (441 MB), so queries are always encoded by the model that embedded the photos |
| `embeddings.npy` | the raw image vectors (float32), for analysis |
| `bundle.json` | model + checkpoint SHA-256, data versions (manifest SHA-256 per set), index parameters, and every measurement below |

The service downloads a bundle at start-up, so **a new model or index is a
redeploy, not a rebuild**.

## Files

```
search_service/model.py        build the model empty and fill it from merged.pt (no Hub download)
search_service/build_index.py  batch job: read manifests, embed (threaded I/O overlapping the GPU), HNSW, measure, upload
search_service/index.py        HNSW index, exact-search reference, recall and latency measurements
search_service/api.py          FastAPI app: /health, /v1/info, /v1/search (GET and POST), /v1/feedback, /docs
search_service/logs.py         JSON log lines that Cloud Logging turns into structured entries
search_service/feedback.py     useful / not-useful votes on results (SQLite), MS4
search_service/storage.py      gs:// / https:// / local file helpers
tests/                         59 unit and API tests (fake encoder, real FastAPI + faiss), no model needed
Dockerfile                     Cloud Run image (CPU PyTorch)
Dockerfile.indexer             batch-job image, built FROM the fine-tuning image (same torch/open_clip stack)
cloudbuild.yaml                builds both images on Cloud Build
deploy/                        build.sh, index_job.sh, deploy.sh, smoke.sh, env.sh (shared settings)
```

**Model loading.** `merged.pt` is a complete state dict, so the architecture
is created with `pretrained=None` and filled from it; only the preprocessing
constants come from open_clip's registry. This gives exactly the embeddings
`glimpse-eval` produces for the same checkpoint (maximum difference 0.0 on
images and captions, checked against the reference loader), without the 6–14
minute Hugging Face download the training job ran into.

## API

Interactive docs (OpenAPI): `<service URL>/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | liveness, `{"status": "ok"}` (not logged) |
| GET | `/v1/info` | model, checkpoint hash, index size and parameters, the job's measurements |
| POST | `/v1/search` | body `{"query": str (1–500 chars), "k": int (1–50, default 10), "sources": [str] (optional)}` |
| GET | `/v1/search?q=…&k=…&source=…` | same, for a browser or a quick curl |
| POST | `/v1/feedback` | body `{"request_id", "query", "image_id", "image_url", "source", "rank", "vote": "up"\|"down"}`; saved with the index name, collection version and a timestamp (201) |
| GET | `/v1/feedback?limit=…&request_id=…` | votes, newest first, with up/down totals |

Every response carries `X-Request-ID`: the caller's, if it is a plain token of at
most 128 characters (`[A-Za-z0-9._:-]`), otherwise a new one. Search responses
also return it as `request_id`. Feedback goes to the SQLite file `FEEDBACK_DB`
(default `/tmp/glimpse-feedback.sqlite3`; the compose stack puts it in a volume.
On Cloud Run `/tmp` does not outlive an instance, so durable feedback there needs
Cloud SQL or Firestore).

Example:

```bash
URL=$(gcloud run services describe glimpse-search --region us-central1 --format 'value(status.url)')

curl -s -X POST "$URL/v1/search" -H "Content-Type: application/json" \
  -d '{"query": "a book about CEOs sitting on a box", "k": 3}'

curl -s "$URL/v1/search?q=a%20dog%20sleeping%20on%20shoes&k=5&source=coco_karpathy5k"
```

Response (shortened; from a local test of the real model on a 120-photo index):

```json
{
  "query": "a dog sleeping on shoes",
  "k": 3,
  "model": "siglip-vit-b16",
  "index": "smoke",
  "photos_searched": 120,
  "took": {"encode_ms": 72.1, "search_ms": 0.22, "total_ms": 72.3},
  "results": [
    {"rank": 1, "score": 0.13235, "image_id": "42", "source": "coco_karpathy5k",
     "image_url": "https://storage.googleapis.com/glimpse-512102-data/datasets/coco/karpathy5k/images/COCO_val2014_000000000042.jpg",
     "caption": "This wire metal rack holds several pairs of shoes and sandals"}
  ]
}
```

`score` is the cosine similarity. SigLIP's raw similarities are small (around
0.05–0.2); only their order matters. `caption` is a reference caption shown
for convenience and is never used for ranking. Invalid input (empty query, k
out of range, query over 500 characters) returns 422 with the reason.

## Build, index, deploy

Prerequisites: `gcloud` logged in with Editor on `glimpse-512102`, and `uv`.
All settings (project, region, tag, run, index name, service account) are in
[`deploy/env.sh`](deploy/env.sh) and can be overridden from the environment.

```bash
# 0. once: lock dependencies (needs download.pytorch.org for the CPU wheels)
cd src/search-service && uv lock && cd -

# 1. build both images on Cloud Build and push them (~10 min)
bash src/search-service/deploy/build.sh
#    if Cloud Build is not allowed for your account (PERMISSION_DENIED), build with local Docker instead
#    (linux/amd64, pushed to Artifact Registry; this is how the MS3 images were built):
BUILDER=local bash src/search-service/deploy/build.sh

# 2. embed the photos and write the bundle (Vertex AI, Spot T4)
LIMIT=200 INDEX_NAME=smoke bash src/search-service/deploy/index_job.sh   # quick check, a few minutes
bash src/search-service/deploy/index_job.sh                             # all ~30k photos
gcloud ai custom-jobs stream-logs <job name printed by the script>

# 3. deploy the API pointing at the bundle, then call it
bash src/search-service/deploy/deploy.sh
bash src/search-service/deploy/smoke.sh
```

Or with Make from the repository root: `make search-build`, `make search-index`,
`make search-deploy`, `make search-smoke`.

**Redeploy** with a new image or a new index:

```bash
TAG=ms3b bash src/search-service/deploy/build.sh && TAG=ms3b bash src/search-service/deploy/deploy.sh
INDEX_NAME=<other bundle> bash src/search-service/deploy/deploy.sh      # new index, same image
```

Each deploy creates a new revision; traffic moves once it passes its start-up
check. To roll back: `gcloud run services update-traffic glimpse-search --region us-central1 --to-revisions <previous revision>=100`
(revisions are listed by `gcloud run revisions list --service glimpse-search --region us-central1`).

**Cloud Run settings** (`deploy.sh`): 2 vCPU, 4 GiB, startup CPU boost,
concurrency 8, 0–3 instances, public (`--allow-unauthenticated`) so the
teaching staff can call it. With 0 minimum instances the service costs nothing
when idle; the first request after a pause waits for start-up (bundle download
+ model load, logged as `load_seconds`). Before a demo, call `/health` once, or
set `--min-instances 1` for the day.

The photos come from the team bucket, which is publicly readable, so the
batch job reads them over HTTPS and the API can return plain image URLs.

## Monitoring

Cloud Run sends the container's stdout to **Cloud Logging**. Every line is a
JSON object (`search_service/logs.py`), so each becomes a structured entry
with a severity and searchable fields.

What is logged:

| Event | Fields |
|---|---|
| `startup` (once per instance) | bundle URI, photos, model, `load_seconds` |
| `request` (every call except `/health`) | method, path, status, `latency_ms`, `request_id` (= `X-Request-ID`), standard `httpRequest`, trace id; for searches also `query` (first 200 characters), `k`, `results`, `top_score`, `encode_ms`, `search_ms` |
| `feedback` (each vote) | `feedback_id`, `vote`, `image_id`, `rank`, `search_request_id`, `query`, `index_name`, `collection_version` |
| errors | severity ERROR for 5xx, WARNING for 4xx, with the stack trace |

Requests are logged at INFO, client errors at WARNING and server errors at
ERROR, so filtering by severity separates them.

Where to see it:

- **Console:** Cloud Run → `glimpse-search` → *Logs* (entries) and *Metrics*
  (request count, latency percentiles, 4xx/5xx, instance count, CPU and memory,
  start-up latency; Cloud Run records these automatically).
- **Command line:**

  ```bash
  # the last 20 searches with their timings
  gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="glimpse-search"
    AND jsonPayload.event="request" AND jsonPayload.path="/v1/search"' \
    --project glimpse-512102 --limit 20 \
    --format 'table(timestamp, jsonPayload.status, jsonPayload.latency_ms, jsonPayload.encode_ms, jsonPayload.query)'

  # one request, by the id from the X-Request-ID header or the UI
  gcloud logging read 'resource.labels.service_name="glimpse-search" AND jsonPayload.request_id="demo-123"' \
    --project glimpse-512102 --limit 10

  # errors only
  gcloud logging read 'resource.labels.service_name="glimpse-search" AND severity>=ERROR' --project glimpse-512102 --limit 20

  # start-ups (cold starts) and how long loading took
  gcloud logging read 'resource.labels.service_name="glimpse-search" AND jsonPayload.event="startup"' --project glimpse-512102 --limit 10
  ```

- **Batch job:** Vertex AI → Training → Custom jobs → the `index-…` job → *View logs*,
  or `gcloud ai custom-jobs stream-logs <job>`. Progress, throughput, HNSW recall
  and search quality are logged as they are measured.

The privacy note for a real photo library: query text is logged here because
the collection is public data. For personal libraries, drop `query` from the
request log (one line in `api.py`) and keep the timings.

## Scale-up measurements

The batch job measures, and stores in `bundle.json` (also returned by `/v1/info`):

- **Throughput**: photos/s end to end (GCS read + decode + GPU), photos/s for the
  encoder alone, time spent waiting on I/O, failed reads.
- **Index**: HNSW build time, recall@10 of HNSW against exact search on 2,000
  caption queries, and single-query latency (p50/p95).
- **Search quality at scale**: text-to-image Recall@1/5/10 and MRR for every
  caption of the held-out sets (TextCaps development, official TextCaps
  validation, COCO Karpathy 5K), searched against **the whole collection** and
  against **their own set only**. The own-set numbers reproduce `glimpse-eval`
  (e.g. COCO R@5 74.57), the whole-collection numbers show how much harder
  search gets with 6× more distractor photos. Training captions are not used as
  queries because the model has seen them.

Collection: TextCaps training 19,757 + development 2,196 + official validation
3,166 + COCO Karpathy 5K 5,000 = **30,119 photos**.

| Measurement | Result |
|---|---|
| Photos indexed | 30,119 (0 failed reads), bundle `gs://glimpse-512102-data/indexes/ms3-siglip-b16-r64-30k/` |
| End-to-end throughput (Spot T4) | 45.9 photos/s (encoder alone 46.1/s; 2.6 s waiting on I/O): 657 s to embed, 796 s for the whole job |
| HNSW build / recall@10 vs exact / latency | 6.4 s build; recall@10 0.951; p50 0.69 ms, p95 0.95 ms per query |
| TextCaps development R@5, own 2.2K / whole 30K | 93.85 / 81.47 |
| COCO R@5, own 5K / whole 30K | 74.57 / 70.58 |
| TextCaps validation R@5, own 3.2K / whole 30K | 90.71 / 77.58 |
| API latency (Cloud Run, warm, 8 queries): encode / search | median ≈ 236 ms / ≈ 4 ms (encode 180–307 ms on 2 vCPU; first call after a cold start ≈ 700 ms) |

The own-set numbers equal `glimpse-eval` exactly (TextCaps development R@5
93.85, COCO 74.57), so the indexed embeddings are the selected model's. Against
the whole 30K collection R@5 drops 4–13 points: TextCaps photos share their
domain (signs, books, bottles), so TextCaps queries lose most; COCO queries
lose least because COCO photos look unlike the TextCaps distractors. The text
encoder runs at about 900 captions/s on the T4. Measured on 13 November 2026
(Vertex AI job `2711239895631790080`).

## Tests

```bash
cd src/search-service && uv run --group dev pytest -q      # or: make search-test
```

28 tests, about one second, no model download: the index (ranking, source
filter, save/load, HNSW vs exact search), the API (search ranking, GET and
POST forms, validation errors, OpenAPI document, one structured log entry per
request, health checks not logged, start-up without `INDEX_URI` fails), the
batch job's data handling (deduplication, limits, unreadable images skipped)
and the retrieval metrics. They use a deterministic fake text encoder; the real
model was checked separately against `glimpse-eval` (see Model loading).
