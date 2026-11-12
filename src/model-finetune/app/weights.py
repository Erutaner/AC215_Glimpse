"""Keep the pretrained weights in our own bucket.

open_clip downloads weights and tokenizers from the Hugging Face Hub. From a
training job that download can crawl (we measured six to nine minutes for one
checkpoint) and it is a dependency on a service we do not control. A job
restarted after a Spot preemption would pay for it again.

So the first job that loads a model saves what the Hub client cached, as one
tar per model, under `weights_cache`; later jobs restore that tar before they
build the model and find every file locally. The tar keeps the Hub cache
layout, so open_clip and the tokenizers need no changes.

    python -m app.weights siglip-vit-b16 clip-vit-b32     # fill the cache ahead of time
"""

from __future__ import annotations

import logging
import os
import re
import sys
import tarfile
import tempfile
from pathlib import Path

from . import storage

log = logging.getLogger("glimpse.finetune.weights")


def hub_dir() -> Path:
    home = os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface")
    return Path(home) / "hub"


def _uri(name: str, cache_uri: str) -> str:
    return storage.join(cache_uri, re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".tar")


def snapshot() -> set[str]:
    """Names of the repositories currently in the local Hub cache."""
    hub = hub_dir()
    if not hub.exists():
        return set()
    return {p.name for p in hub.iterdir() if p.is_dir() and not p.name.startswith(".")}   # skip .locks


def restore(name: str, cache_uri: str) -> bool:
    """Unpack the saved Hub cache of `name`, if there is one. True when restored."""
    if not cache_uri:
        return False
    uri = _uri(name, cache_uri)
    if not storage.exists(uri):
        return False
    hub = hub_dir()
    hub.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        local = storage.download(uri, Path(folder) / "weights.tar")
        with tarfile.open(local) as tar:
            tar.extractall(hub, filter="data")
    log.info("restored pretrained weights of %s from %s", name, uri)
    return True


def save(name: str, cache_uri: str, before: set[str]) -> bool:
    """Save the repositories that appeared in the Hub cache since `before`."""
    if not cache_uri:
        return False
    uri = _uri(name, cache_uri)
    new = sorted(snapshot() - before)
    if not new or storage.exists(uri):
        return False
    hub = hub_dir()
    with tempfile.TemporaryDirectory() as folder:
        local = Path(folder) / "weights.tar"
        with tarfile.open(local, "w") as tar:
            for repo in new:
                tar.add(hub / repo, arcname=repo)     # symlinks inside the cache are kept as symlinks
        storage.upload(local, uri)
    log.info("saved pretrained weights of %s to %s (%s)", name, uri, ", ".join(new))
    return True


def main(argv: list[str] | None = None) -> int:
    from .config import TrainConfig
    from .train import build_model

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    storage.quiet_libraries()
    cache_uri = TrainConfig().weights_cache
    for name in (sys.argv[1:] if argv is None else argv):
        if restore(name, cache_uri):
            continue
        before = snapshot()
        build_model(name)
        save(name, cache_uri, before)
    return 0


if __name__ == "__main__":
    sys.exit(main())
