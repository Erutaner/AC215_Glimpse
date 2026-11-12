"""Read and write files on local disk or in a bucket with the same calls.

Paths with a scheme (gs://bucket/key) go through fsspec; plain paths use the
local filesystem. Uploads to a bucket are atomic per object, and local writes
go through a temporary file, so a job killed mid-write never leaves a
half-written checkpoint behind.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any


def quiet_libraries() -> None:
    """Keep per-request INFO lines of the storage libraries out of the job log
    (fsspec writes one line per image it reads)."""
    import logging

    for name in ("fsspec", "gcsfs", "google", "urllib3", "aiohttp"):
        logging.getLogger(name).setLevel(logging.WARNING)


def is_remote(path: str) -> bool:
    return "://" in str(path)


def join(base: str, *parts: str) -> str:
    out = str(base).rstrip("/")
    for part in parts:
        out += "/" + str(part).strip("/")
    return out


def _fs(path: str):
    import fsspec

    return fsspec.core.url_to_fs(path)


def exists(path: str) -> bool:
    if is_remote(path):
        fs, key = _fs(path)
        fs.invalidate_cache()
        return fs.exists(key)
    return Path(path).exists()


def download(src: str, dst: str | Path) -> Path:
    """Copy a file to local disk. `src` may be local or remote."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    if is_remote(src):
        fs, key = _fs(src)
        fs.get(key, str(tmp))
    else:
        shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    return dst


def upload(src: str | Path, dst: str) -> str:
    """Copy a local file to `dst` (local or remote)."""
    if is_remote(dst):
        fs, key = _fs(dst)
        fs.put(str(src), key)
    else:
        target = Path(dst)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        shutil.copyfile(src, tmp)
        os.replace(tmp, target)
    return dst


def read_text(path: str) -> str:
    if is_remote(path):
        fs, key = _fs(path)
        return fs.cat_file(key).decode("utf-8")
    return Path(path).read_text(encoding="utf-8")


def write_text(path: str, text: str) -> None:
    if is_remote(path):
        fs, key = _fs(path)
        fs.pipe_file(key, text.encode("utf-8"))
    else:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".part")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)


def read_json(path: str) -> Any:
    return json.loads(read_text(path))


def write_json(path: str, value: Any) -> None:
    write_text(path, json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def sha256_file(path: str | Path, length: int = 64) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:length]
