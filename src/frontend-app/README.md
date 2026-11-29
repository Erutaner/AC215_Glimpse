# frontend-app — the web app

A static single-page app (vanilla ES modules, no build step) served by nginx. nginx also
proxies `/api/` to the API service and serves `/media/` (thumbnails and display images,
no EXIF) straight from the data volume, so the browser talks to one origin.

## MS4 interface handoff (2026-11-29)

Base: MS3 `6b585c98d4f11804d04eefcfd953802aa8ffe92a`, published as
[`milestone4`](https://github.com/Erutaner/AC215_Glimpse/tree/milestone4).
Romy's branch is `romy-ms4-frontend`; UI implementation will follow in the same draft PR.

**Proposed browser route; not wired yet:** same-origin `POST /api/demo/search`
with `Content-Type: application/json` and this body:

```json
{"query":"a book about CEOs sitting on a box","k":10}
```

Douglas will proxy this to the existing search service's `POST /v1/search`,
preserving the JSON request, response fields, and upstream error status/body.
The current [client](public/js/api.js) prepends `/api/v1`: `api.search(body)`
currently calls `/api/v1/search`. The new call must use the explicit root-relative
URL `/api/demo/search`, bypassing that prefix (otherwise it would become
`/api/v1/api/demo/search`). Current nginx only forwards `/api/` to `api-service`;
the demo route still needs Douglas's wiring.

The [committed live response](../../docs/screenshots/ms3/search-api-live-20261114.json)
is the 2026-11-14 capture for the query above with **`k=3` and three results**,
model `siglip-vit-b16`, index `ms3-siglip-b16-r64-30k`, and `photos_searched=30119`.
Keep it unchanged: it is historical evidence, not a new `k=10` response or a
guarantee of current service results. Use it for initial rendering checks; any
ten-result fixture must be separate and identify its own provenance.

| Response fields | Romy's UI use |
|---|---|
| `results[].image_url`, `caption` | Image and reference caption; caption can be empty, so provide fallback text. Captions are not used for ranking. |
| `results[].rank`, `score`, `source` | Rank, cosine similarity, and dataset label; show score as a decimal, not a confidence percentage. Preserve service order. |
| `results[].image_id` | Result identity, paired with `source` for the UI key. |
| `query`, `results.length`, `k` | Query and actual returned count versus requested count; allow fewer than ten or zero results. |
| `model`, `index`, `photos_searched`, `took.total_ms` | Compact service/model and timing summary; `took` also includes `encode_ms` and `search_ms`. Service timing excludes browser/proxy latency. |

The [schema](../search-service/search_service/api.py) accepts a nonblank query
of at most 500 characters and integer `k` from 1 to `MAX_K` (default 50;
request default 10); optional `sources` is omitted for this demo.
The existing [search view](public/js/views/library.js) requests `k=60` and uses
`matched_tags`, `plan`, and nested `photo` data with `thumb_url`/`id`.
The demo response has flat result objects instead. Romy's UI must render those
fields directly, with loading, empty, failed-request, and failed-image states;
existing library actions such as favorites and photo-detail lookup do not have
a contract in this demo response.

**Douglas:** wire the exact browser-to-upstream route above and confirm it works
through the frontend origin before live integration. **Wendy:** use this request,
the linked schema, and the unchanged `k=3` fixture for contract/CI checks: verify
the explicit URL, JSON field types, variable result count, and 422 validation
errors (`detail` can be a string or validation array), plus proxy/service failures.
Her `wendy-ci` branch remains separate for her to integrate. This handoff changes
documentation only; application code, CI, Docker, and cloud setup remain with
their assigned tasks. Romy can begin fixture-backed UI work now; live integration
depends on Douglas confirming the proposed route.

## Screens

| Route | What |
|---|---|
| `#/` | hero + search with suggestions; filters (year, place, camera, sort, density); timeline grid grouped by month, infinite scroll |
| `#/search?q=` | results with match scores, matched concepts, the planner's prompts/filters and any relaxation |
| photo dialog | display image, EXIF-derived details, concepts with probabilities, quality, duplicate notice, albums, favorite, find similar, trash; ← → keys |
| `#/collections`, `#/collection/:id` | trips & events with cover mosaics; albums (create, rename, delete, add/remove photos) |
| `#/duplicates`, `#/trash` | review groups, keep the best, remove the rest; restore |
| `#/insights` | stat tiles and single-hue SVG charts (year, month, place, country, weekday, hour, camera, concept) with hover tooltips and table views |
| `#/ask` | the assistant: cited photos, "how I found this" tool trace, persistent session |
| `#/upload` | drag & drop anywhere; progress; "understanding…" until the processor is done |
| `#/how` | the pipeline and the live model information |

Light and dark themes (system or toggle), responsive down to phone width, keyboard
shortcuts (`/` focuses search, `Esc` closes).

## Develop

The files in `public/` are served as-is; edit and reload. To rebuild the image:

```bash
docker compose up -d --build frontend
```

Screenshots for the docs are produced with `tools/screenshot.py` (Playwright).
