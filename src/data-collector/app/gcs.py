"""Optional upload of the raw library to the user's Cloud Storage bucket.

Credentials: GOOGLE_APPLICATION_CREDENTIALS normally points at a mounted
service-account key. If that file is missing (e.g. on a GCE VM with an attached
service account) we unset the variable so Application Default Credentials can
fall back to the metadata server. If no credentials resolve at all, the upload
is skipped with a warning: the local pipeline must keep working without GCP.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

log = logging.getLogger("glimpse.collector.gcs")


def configure_credentials() -> None:
    path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if path and not Path(path).is_file():
        log.info("no key file at %s; relying on Application Default Credentials", path)
        os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)


def upload_tree(local_root: Path, bucket_name: str, prefix: str, workers: int = 8) -> int:
    """Upload every file under local_root to gs://bucket/prefix/<relative path>.
    Returns the number of files uploaded (existing blobs are skipped)."""
    if not bucket_name:
        log.warning("GCS_BUCKET not set; skipping upload")
        return 0
    configure_credentials()
    try:
        from google.cloud import storage

        client = storage.Client()
        bucket = client.bucket(bucket_name)
        bucket.reload()
    except Exception as e:
        log.warning("GCS unavailable (%s: %s); skipping upload", type(e).__name__, e)
        return 0

    # the done marker (.collector-done.json) is uploaded too, so a VM that syncs the
    # bucket does not rebuild the library
    files = sorted(p for p in local_root.rglob("*") if p.is_file() and p.name != ".DS_Store")
    existing = {b.name for b in client.list_blobs(bucket_name, prefix=prefix + "/")}
    todo = [p for p in files if f"{prefix}/{p.relative_to(local_root).as_posix()}" not in existing]
    log.info("GCS: %d files, %d already in gs://%s/%s, uploading %d", len(files), len(files) - len(todo), bucket_name, prefix, len(todo))

    def _up(p: Path) -> None:
        blob = bucket.blob(f"{prefix}/{p.relative_to(local_root).as_posix()}")
        blob.upload_from_filename(str(p))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_up, todo))
    return len(todo)
