# data-processor — ingestion and preprocessing

Processes every image in `data/raw/library` once, then keeps watching the folder so
uploads from the app are understood within seconds.

## Per file

| Step | Output |
|---|---|
| SHA-256 | exact copies become `photo_aliases`, never a second photo |
| EXIF (Pillow) | date with time zone (file mtime as fallback), GPS, camera, lens, exposure, attribution |
| Reverse geocoding (offline, GeoNames via `reverse_geocoder`) | city / region / country / display label; GPS never leaves the database |
| Thumbnails | `derived/thumbs/<id>.jpg` (480 px) and `derived/display/<id>.jpg` (≤1600 px), re-encoded **without EXIF** |
| Perceptual hashes | pHash, dHash |
| Quality signals | variance of Laplacian (sharpness), mean luma, clipped fraction, flat-colour fraction |
| Screenshot heuristic | no camera EXIF + flat colours / phone aspect ratio / CLIP "screenshot" probability |
| Embedding (via embed-service) | 512-d CLIP vector + LAION aesthetic score |
| Concept tags | top-5 of 226 zero-shot prompts with probabilities |
| Stores | row in Postgres `photos`; vector + filter metadata in ChromaDB |

## Per library (after every batch)

- **Near-duplicate groups**: cosine ≥ 0.96, or pHash ≤ 6, or taken ≤ 3 min apart with
  cosine ≥ 0.90 / pHash ≤ 12 → union-find → `dup_groups` with the best photo by quality.
- **Events / trips**: time gaps (36 h, or 6 h with a move > 50 km) split the timeline;
  events with ≥ 5 photos become automatic collections.
- Consistency repair: photos without a vector are re-embedded on start-up.

Every run is recorded in `ingest_runs` (counts, embedding model, DVC data version).

## Run

```bash
docker compose up data-processor      # waits for postgres, chromadb, embed-service, collector
docker compose logs -f data-processor
```

| Variable | Default |
|---|---|
| `DATABASE_URL` | postgresql://…@postgres:5432/glimpse |
| `CHROMA_HOST` / `CHROMA_PORT` / `CHROMA_COLLECTION` | chromadb / 8000 / photos |
| `EMBED_SERVICE_URL` | http://embed-service:8100 |
| `WATCH_INTERVAL_SECONDS` | 5 |

The container reports healthy (`/tmp/initial_batch_done`) once the initial batch is
processed; the API waits for that.

Reference run: 961 files → 951 photos + 10 aliases in 3 min on a laptop GPU
(32 files per ~6 s; the GPU embedding is a small part, thumbnails and hashing dominate).

## Tests

```bash
uv run pytest -q   # EXIF parsing, screenshot heuristic, quality, tagging, grouping, events
```
