# data/

Git-ignored; tracked with DVC. Layout:

| Path | Contents | Produced by |
|---|---|---|
| `cache/unsplash-lite/` | Unsplash Lite TSVs (photos, keywords) | data-collector (downloaded once) |
| `raw/library/` | the photo library: `YYYY/MM/IMG_xxxx.jpg` with real EXIF, `exports/` (copies), `screenshots/`, `uploads/` (from the app) | data-collector; the app |
| `derived/thumbs/`, `derived/display/` | re-encoded images without EXIF | data-processor |
| `eval/` | `library_manifest.csv` (ground truth), `trips.json`, `queries_natural.json`, `collector_summary.json` | data-collector; model-training |

Restore a snapshot with `dvc pull` (remote: `gs://glimpse-512102-data/dvc`); the raw
library is also mirrored at `gs://glimpse-512102-data/library/raw/`.
