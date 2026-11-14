"""Read and write files that may live on GCS, behind HTTPS or on local disk."""

from __future__ import annotations

import json
import shutil
import urllib.request
from pathlib import Path
from typing import Any

PUBLIC_GCS = "https://storage.googleapis.com/"


def is_gcs(uri: str) -> bool:
    return uri.startswith("gs://")


def join(base: str, *parts: str) -> str:
    if is_gcs(base) or "://" in base:
        return "/".join([base.rstrip("/"), *(p.strip("/") for p in parts)])
    return str(Path(base, *parts))


def public_url(uri: str) -> str:
    """gs://bucket/key -> https URL (the team bucket is publicly readable)."""
    return PUBLIC_GCS + uri[len("gs://"):] if is_gcs(uri) else uri


def _split(uri: str) -> tuple[str, str]:
    bucket, _, key = uri[len("gs://"):].partition("/")
    return bucket, key


def _client():
    from google.cloud import storage  # imported lazily: tests and local runs need not have it

    return storage.Client()


def fetch(uri: str, dst: str | Path) -> Path:
    """Copy `uri` to the local file `dst` and return it."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if is_gcs(uri):
        bucket, key = _split(uri)
        _client().bucket(bucket).blob(key).download_to_filename(str(dst))
    elif uri.startswith(("http://", "https://")):
        with urllib.request.urlopen(uri, timeout=600) as r, dst.open("wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    else:
        if Path(uri).resolve() != dst.resolve():
            shutil.copyfile(uri, dst)
    return dst


def put(src: str | Path, uri: str) -> str:
    """Copy the local file `src` to `uri` (gs:// or a local path)."""
    if is_gcs(uri):
        bucket, key = _split(uri)
        _client().bucket(bucket).blob(key).upload_from_filename(str(src))
    else:
        Path(uri).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, uri)
    return uri


def read_json(uri: str) -> Any:
    if is_gcs(uri):
        bucket, key = _split(uri)
        return json.loads(_client().bucket(bucket).blob(key).download_as_text())
    if uri.startswith(("http://", "https://")):
        with urllib.request.urlopen(uri, timeout=60) as r:
            return json.loads(r.read())
    return json.loads(Path(uri).read_text())
