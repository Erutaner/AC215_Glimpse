# data-collector — build the photo library

One-shot container that turns the [Unsplash Lite research dataset](https://unsplash.com/data)
into one person's photo library, with the story written into the files as real EXIF.

## What it does

1. Downloads/extracts the Unsplash Lite TSVs (cached in `data/cache/unsplash-lite/`).
2. Keeps photos that have GPS, a camera model, an AI description and a decent size (≈6.9k of 25k).
3. Plans a **persona**: home city (San Francisco) plus trips chosen from the dataset's city and
   country clusters (`app/config.py: TRIPS`), scheduled without overlap on a 2023–2026 timeline
   with plausible months (skiing in winter, Iceland in summer). Each photo gets a timestamp,
   a time zone from its longitude, a camera (65 % the persona's iPhone, 35 % the original
   camera with its real exposure values) and jittered GPS.
4. Downloads the photos (≤1280 px) and saves them as JPEG with EXIF: `DateTimeOriginal` +
   `OffsetTimeOriginal`, GPS, Make/Model/Lens, exposure, `Artist`/`Copyright` attribution.
   Files are named like a phone's (`2025/07/IMG_0412.jpg`).
5. Plants what real libraries contain: near-duplicate **variants** (burst frame, blur,
   under-exposure, re-crop; seconds after the base photo), byte-identical **copies**
   under `exports/`, and synthetic phone **screenshots** (PNG/JPEG, no EXIF).
6. Writes ground truth for evaluation only: `data/eval/library_manifest.csv`,
   `trips.json`, `collector_summary.json`.
7. Uploads `data/raw/library` to `gs://$GCS_BUCKET/library/raw/` (skipped with a warning
   if no credentials resolve) and writes a done marker so re-runs are no-ops.

Everything is deterministic for a given `DATA_SEED` and dataset version; the library is
rebuilt only when the configuration fingerprint changes.

## Run

```bash
docker compose run --rm data-collector        # part of `docker compose up` anyway
```

| Variable | Default | Meaning |
|---|---|---|
| `LIBRARY_TARGET_PHOTOS` | 820 | source photos to select |
| `DATA_SEED` | 215 | random seed |
| `DATA_DIR` | /data | data volume |
| `GCS_BUCKET`, `GOOGLE_APPLICATION_CREDENTIALS` | | upload target and credentials |

Output of the reference run: 820 originals, 117 variants, 10 copies, 14 screenshots
(961 files), 23 trips + home.

## Tests

```bash
uv run pytest -q   # planner scheduling, EXIF round-trip, variants, screenshots
```
