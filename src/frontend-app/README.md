# frontend-app — the web app

A static single-page app (vanilla ES modules, no build step) served by nginx. nginx also
proxies `/api/` to the API service and serves `/media/` (thumbnails and display images,
no EXIF) straight from the data volume, so the browser talks to one origin.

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
