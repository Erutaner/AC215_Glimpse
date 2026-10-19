# Glimpse — architecture

## 1. Data flow

```mermaid
sequenceDiagram
  participant U as User / phone
  participant C as data-collector
  participant L as data/raw/library (volume + GCS)
  participant P as data-processor
  participant E as embed-service (CLIP)
  participant DB as Postgres
  participant V as ChromaDB
  participant A as api-service
  participant G as Gemini (Vertex AI)
  participant F as frontend

  C->>L: photos with real EXIF (+ variants, copies, screenshots)
  C->>L: upload to gs://bucket/library/raw
  loop every file (batches of 32)
    P->>L: read bytes, sha256, EXIF, pixels
    P->>P: geocode, thumbnails (no EXIF), pHash/dHash, sharpness/exposure, screenshot heuristic
    P->>E: POST /embed/image {paths}
    E-->>P: 512-d unit vectors + aesthetic score
    P->>P: zero-shot concept tags (226 prompts)
    P->>V: upsert vectors + filter metadata
    P->>DB: insert photo row
  end
  P->>DB: duplicate groups (union-find) + events/collections
  P->>L: watch folder every 5 s for uploads
  U->>F: "snowy mountains in Iceland last summer"
  F->>A: POST /api/v1/search
  A->>G: plan (structured output): prompts + filters
  A->>E: POST /embed/text
  A->>V: query(vector, where=filters)
  A->>DB: hydrate rows, SQL-only filters
  A-->>F: ranked photos + matched concepts + the plan
  U->>F: "What did I do on my Japan trip?"
  F->>A: POST /api/v1/chat
  A->>G: tools: search_photos, count_photos, photo_stats, list_photos, get_photo, list_collections, library_overview
  G->>A: function calls
  A->>A: execute tools, attach thumbnails of results
  G-->>A: answer with [photo:ID] citations
  A-->>F: answer + cited photos + tool trace
```

## 2. Containers

| Container | Build context | Entry point | Talks to |
|---|---|---|---|
| `embed-service` | `src/model-deploy` | `uvicorn app.main:app` on 8100 | — (GPU if present) |
| `data-collector` | `src/data-collector` | `python -m app.main` (exits 0) | Unsplash CDN, GCS |
| `data-processor` | `src/data-processor` | `python -m app.main` (initial batch, then watch loop) | embed-service, Postgres, ChromaDB |
| `api-service` | `src/api-service` | `uvicorn app.main:app` on 8000 | embed-service, Postgres, ChromaDB, Vertex AI |
| `mcp-service` | `src/mcp-service` | `python -m app.server` on 8080 | api-service |
| `frontend` | `src/frontend-app` | nginx on 80 (→ 3000) | api-service (proxy), data volume (media) |
| `model-training` | `src/model-training` | `python -m app.main` (profile `eval`) | Hugging Face, api-service, embed-service, Postgres, ChromaDB |

Startup order is enforced by Compose health checks: databases → embed-service →
collector (`service_completed_successfully`) → processor (`service_healthy` once the
initial batch is done) → API → MCP, frontend.

**Credentials.** The host directory `SECRETS_DIR` is mounted read-only at `/secrets`;
`GOOGLE_APPLICATION_CREDENTIALS=/secrets/glimpse-sa.json`. If the file is absent the
services unset the variable and fall back to Application Default Credentials (the
metadata server on a GCE VM), so the same images run locally with a key and on the VM
without one. No secret value appears in images, Compose files or the repository.

**Volumes.** `./data` is bind-mounted at `/data` in the pipeline and the API
(`raw/library` = input photos, `derived/thumbs|display` = re-encoded images,
`eval/` = ground truth, `cache/` = datasets); nginx mounts `./data/derived` read-only.
Databases use named volumes.

## 3. Storage

### Postgres (`db/init/001_schema.sql`)

- `photos` — one row per unique image (by SHA-256): path, size, EXIF fields (date with
  time zone, GPS, camera, exposure), geocoded place, quality signals, aesthetic score,
  perceptual hashes, concept tags, duplicate group, event, soft-delete timestamp.
- `photo_aliases` — files whose bytes matched an existing photo (exact copies).
- `dup_groups` — near-duplicate groups with the chosen best photo and the signals that linked them.
- `collections` / `collection_photos` — automatic events (`kind='auto'`) and user albums (`'manual'`).
- `favorites`, `chat_sessions`, `ingest_runs` (evidence: mode, counts, model, DVC data version).

### ChromaDB

Collection `photos` (cosine): id = photo id, 512-d CLIP vector, metadata
`{year, month, ts, country, city, place, camera_model, is_screenshot, deleted, dup_group, event_id}`.
Filters that Chroma can evaluate run before ranking (`where`), the rest (favorites,
collection membership, free-text place, camera substring) are applied in SQL on the
over-fetched candidates.

## 4. Algorithms

**Concept tags.** 226 prompts ("a photo of a dog", …) embedded once per run; per image
`softmax(100 · cos)` over the vocabulary; top-5 kept with their probabilities. They
explain matches in the UI (tags closest to the query are highlighted) and feed the
screenshot heuristic.

**Screenshot detection.** No camera EXIF *and* (≥45 % of pixels in the three most
common colours, or a phone-like aspect ratio with ≥25 %, or CLIP's "screenshot/document"
probability ≥0.5 with ≥15 %). Screenshots are kept but excluded from search by default.

**Quality.** `0.40·sharpness + 0.25·exposure + 0.35·aesthetic`, where sharpness is the
log-scaled variance of the Laplacian, exposure penalises mid-tone distance and clipped
pixels, and aesthetic is the LAION linear head (1–10) rescaled.

**Near-duplicates.** Candidate pairs = cosine ≥ 0.90 (vectorised over the library).
A pair is linked if pHash Hamming ≤ 6, or cosine ≥ 0.96, or (taken ≤ 180 s apart and
(cosine ≥ 0.90 or pHash ≤ 12)). Union-find → groups; the best photo is the one with the
highest quality. Group ids are content-derived so re-runs are stable; a user's
resolution (`resolved_at`) survives re-grouping.

**Events.** Sort by time; start a new event after a 36 h gap, or a 6 h gap with a move of
more than 50 km (or a change of place when GPS is missing); merge events of fewer than
3 photos into a same-place neighbour within 3 days. Events with ≥ 5 photos become
automatic collections named "Place · Month Year".

**Query planning.** A cheap regex gate decides whether the query mentions time, place,
camera or counting. If so, Gemini (structured output, temperature 0) returns
`{intent, prompts[], concept, filters{date_from, date_to, country, city, place, camera}, group_by}`
with today's date and the library's known places/cameras in context. Plain visual
queries skip the model entirely. If a planned filter yields nothing, the API relaxes
time → place → camera and says so in the response.

**Concept counting.** For "how many photos of X": candidates by metadata, cosine of each
vector with "a photo of X"; counts above 0.27 are *confident*, between 0.235 and 0.27
*uncertain*, reported separately (thresholds calibrated in `model-training`).

**Assistant.** Function calling with a bounded loop (≤ 4 tool rounds, then a forced
final answer). Tool results include up to 4 thumbnails each as image parts in a
separate turn, so the model answers from what the photos show; `[photo:ID]` citations
are parsed into the response. Sessions persist in Postgres (last 40 turns).

## 5. API (prefix `/api/v1`, OpenAPI at `/docs`)

| Method | Path | Purpose |
|---|---|---|
| GET | `/library`, `/library/overview`, `/ingest/status` | summary numbers, pending uploads |
| GET | `/photos`, `/photos/{id}`, `/photos/{id}/similar`, `/photos/{id}/thumb|display` | browse, detail (with prev/next, group, collections), neighbours |
| POST | `/photos/upload` · DELETE `/photos/{id}` · POST `/photos/{id}/restore` | inbox upload, soft delete, restore |
| POST | `/search`, `/search/image` | natural-language search (planner + CLIP), search by example image |
| POST | `/query` | complex query: count / list / stats with a transparent plan |
| POST | `/chat` · GET `/chat/{session}` | the assistant |
| GET | `/stats?by=year|month|country|city|camera|weekday|hour|tag` | breakdowns with the same filters as `/photos` |
| GET | `/duplicates` · POST `/duplicates/{id}/resolve` | review and clean up |
| GET/POST/PATCH/DELETE | `/collections…` | trips (read-only) and albums |
| PUT/DELETE | `/favorites/{id}` | favorites |
| GET | `/tools` · POST `/tools/{name}` | the tool registry used by the assistant and the MCP server |

GPS coordinates are never part of any response.

## 6. Why these choices

- **CLIP as a separate service**: the only GPU component, the unit that bulk uploads
  queue against, and what gets autoscaled in MS5; everything else is CPU and cheap.
- **Postgres + ChromaDB rather than one store**: vectors want an ANN index with light
  metadata filters; counting, grouping and edits want SQL. The API joins the two.
- **Processor as batch-then-watch**: one container gives both the reproducible
  "pipeline runs once" story and live uploads, with the same code path.
- **LLM only where language is involved**: ranking is pure CLIP (fast, measurable);
  the model plans and explains. A provider switch keeps Gemini, Claude and self-hosted
  open weights interchangeable.
- **Deterministic ground truth**: because the library is constructed, every feature has
  a measurable target (search, duplicates, best-shot, trips, screenshots, counts, QA).
