# frontend-app — the web app

A static single-page app (vanilla ES modules, no build step) served by nginx. nginx also
proxies `/api/` to the API service and serves `/media/` (thumbnails and display images,
no EXIF) straight from the data volume, so the browser talks to one origin.

## MS4 interface handoff (2026-11-29)

Base: MS3 `6b585c98d4f11804d04eefcfd953802aa8ffe92a`, published as
[`milestone4`](https://github.com/Erutaner/AC215_Glimpse/tree/milestone4).
Romy's branch is `romy-ms4-frontend`; implementation and preview are in
[PR #1](https://github.com/Erutaner/AC215_Glimpse/pull/1).

**Implemented browser request; live proxy still pending:** same-origin `POST /api/demo/search`
with `Content-Type: application/json` and this body:

```json
{"query":"a book about CEOs sitting on a box","k":10}
```

Douglas will proxy this to the existing search service's `POST /v1/search`,
preserving the JSON request, response fields, and upstream error status/body.
The [client](public/js/api.js) retains `/api/v1` for personal-library calls:
`api.search(body)` calls `/api/v1/search`. `api.demoSearch(query)` uses the explicit
root-relative URL `/api/demo/search`, bypassing that prefix. Current nginx only forwards `/api/` to `api-service`;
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
The personal-library [search view](public/js/views/library.js) still requests `k=60` and uses
`matched_tags`, `plan`, and nested `photo` data with `thumb_url`/`id`.
The [demo view](public/js/views/demo.js) renders flat result objects directly,
with loading, empty, failed-request, missing-caption, and failed-image states.
Demo cards have no favorites or photo-detail actions because those IDs belong
to a separate index. Images use `object-fit: contain` so book text is not cropped.

The existing search box now offers **Personal library** (default) or **Indexed
demo collection**. Choose a collection, enter a query, and submit. Demo URLs use
`#/search?q=...&collection=demo`; subsequent searches and suggestions retain that
choice. Changing the selector applies to the next submission; existing results
retain their collection heading. Submitting the same query again retries it.

**Douglas:** wire the exact browser-to-upstream route above and confirm it works
through the frontend origin before live integration. **Wendy:** use this request,
the linked schema, and the unchanged `k=3` fixture for contract/CI checks: verify
the explicit URL, JSON field types, variable result count, and 422 validation
errors (`detail` can be a string or validation array), plus proxy/service failures.
Her `wendy-ci` branch remains separate for her to integrate. Douglas also owns
feedback; CI, Docker, and cloud configuration are unchanged here. Live integration
depends on Douglas confirming the route through the frontend origin. The shipped
client has no fixture fallback: a failed live request displays an error.
Douglas will also verify a live query and capture the live demo. Wendy's CI
follow-up includes a browser-level query/result assertion. A small remaining
client issue is that 422 validation arrays currently display as `[object Object]`;
formatting those errors readably is follow-up, not a blocker for this handoff.

### Reproduce the saved-response preview

From the repository root, with Python 3.12 (standard library only):

```powershell
python tools/preview_frontend.py
```

On Romy's existing Windows workspace, the verified interpreter command is:

```powershell
& '../../MS3/.cache/python/cpython-3.12.14-windows-x86_64-none/python.exe' tools/preview_frontend.py
```

Open [the populated preview](http://127.0.0.1:4173/#/search?q=a%20book%20about%20CEOs%20sitting%20on%20a%20box&collection=demo),
or open the root URL and select the demo collection in the search form. Stop with
Ctrl+C. If port 4173 is occupied, use `--port 4174` and adjust the browser URL.

This local-only development server serves `public/`, stubs personal-library
metadata/search, and answers ordinary demo queries with the **unchanged fixture
bytes**. It does not run SigLIP or contact the live search service. The images
still load from their public URLs and need internet access. Fixture handling and
the preview banner exist only in `tools/preview_frontend.py`, outside the shipped
nginx `public/` directory. POSTs are recorded in ignored
`tmp/frontend-preview-requests.jsonl`.

For state checks, submit the exact demo queries `loading` (12-second delay),
`empty`, `failure` (HTTP 503), `missing caption`, or `broken image`. These are
local synthetic variations; they never modify the committed MS3 fixture.

Desktop Chrome verification on 2026-11-29 exercised the actual selector, search
form, router, and client. The request log confirmed `/api/demo/search`, JSON
content type, and `k=10`; the unchanged fixture rendered three records in order
(scores 0.15174, 0.11107, 0.10768) and collection size 30,119. Loading, zero results,
503 errors, caption/image fallbacks, repeat/same-query searches, and switching
both ways passed. Personal search still sent `/api/v1/search` with `k=60` and
rendered its existing empty state against the stub. JavaScript syntax, client
request/error checks, local links, and `git diff --check` also passed.
The four dependency-free client regression tests are in
[`tests/frontend-client.test.mjs`](../../tests/frontend-client.test.mjs);
run `node --test tests/frontend-client.test.mjs` with Node 20+. They were executed
through the available Node tool runtime on this laptop (Node is not on PowerShell's PATH).
Live proxy/service integration, populated personal-library rendering, mobile
layout, and Wendy's CI were not exercised.

![Desktop preview using the saved MS3 response, not a live k=10 result](../../docs/screenshots/ms4/siglip-search-saved-ms3-preview.png)

## Screens

| Route | What |
|---|---|
| `#/` | hero + search with suggestions; filters (year, place, camera, sort, density); timeline grid grouped by month, infinite scroll |
| `#/search?q=` | results with match scores, matched concepts, the planner's prompts/filters and any relaxation |
| `#/search?q=...&collection=demo` | SigLIP demo results with rank, decimal similarity, source, reference caption, and actual collection/result counts |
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
