# data/

Git-ignored; tracked with DVC. Layout:

| Path | Contents | Produced by |
|---|---|---|
| `cache/unsplash-lite/` | Unsplash Lite TSVs (photos, keywords) | data-collector (downloaded once) |
| `raw/library/` | the photo library: `YYYY/MM/IMG_xxxx.jpg` with real EXIF, `exports/` (copies), `screenshots/`, `uploads/` (from the app) | data-collector; the app |
| `derived/thumbs/`, `derived/display/` | re-encoded images without EXIF | data-processor |
| `eval/` | `library_manifest.csv` (ground truth), `trips.json`, `queries_natural.json`, `collector_summary.json` | data-collector; model-training |

## Versioning

`raw/library` and `eval` are DVC outputs; the pointer files `raw/library.dvc` and
`eval.dvc` are what git tracks, and their `md5` is the data version the processor
writes to `ingest_runs.data_version`.

| Task | Command | Needs |
|---|---|---|
| Restore the snapshot git points at | `dvc pull` | nothing: the default remote `public` is `https://storage.googleapis.com/glimpse-512102-data/dvc` (public read, ~25 s) |
| Check the working copy against it | `dvc status -c` | nothing |
| Publish a new snapshot (maintainers) | `dvc add data/raw/library data/eval && dvc push -r gcs`, then commit the `.dvc` files | a service-account key in `.dvc/config.local` (`credentialpath`), never committed |

Both remotes hold the same objects under `dvc/files/md5/`. The raw library is also
mirrored as plain files at `gs://glimpse-512102-data/library/raw/`, which is what the
data-collector downloads on a first start, so running the app never requires DVC.
