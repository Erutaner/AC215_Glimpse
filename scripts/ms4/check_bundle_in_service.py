"""Load an index bundle with the search service's own code and answer real queries.

    python check_bundle_in_service.py gs://.../indexes/<bundle> SOURCE=gs://.../<held-out manifest>.jsonl [N]

Runs inside the unchanged search-service image (the one deployed on Cloud Run),
so it answers one question before anyone redeploys: does the service as it is
load this bundle, how long does that take, how much memory does it need, and
do real captions come back with their own photo? It calls the same two
functions a request goes through (`encoder.encode_texts`, `index.query`).

The process is pinned to CHECK_CPUS cores (default 2, the Cloud Run setting).
Prints one JSON object. `scripts/ms4/submit_scale_jobs.py check` runs it as a
Vertex AI job.
"""

from __future__ import annotations

import json
import os
import resource
import sys
import time
from pathlib import Path

CPUS = int(os.environ.get("CHECK_CPUS", "2"))
os.sched_setaffinity(0, set(range(CPUS)))        # before torch and faiss start their thread pools

import numpy as np  # noqa: E402

from search_service import api, storage  # noqa: E402


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def percentiles(values: list[float]) -> dict:
    arr = np.asarray(values)
    return {"p50": round(float(np.percentile(arr, 50)), 2), "p95": round(float(np.percentile(arr, 95)), 2)}


def main() -> int:
    uri, query_spec = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    source, _, manifest_uri = query_spec.partition("=")
    folder = Path("/tmp/bundle")

    t = time.perf_counter()
    engine = api.load_engine(uri, folder)
    load_seconds = time.perf_counter() - t
    import faiss
    import torch

    torch.set_num_threads(CPUS)
    faiss.omp_set_num_threads(CPUS)
    out = {
        "bundle": uri, "photos": engine.index.size, "cpus": CPUS,
        "load_seconds": round(load_seconds, 1), "peak_rss_mb_after_load": peak_rss_mb(),
        # On Cloud Run /tmp is memory, so what stays there counts against the memory limit too.
        "files_left_in_tmp_mb": {p.name: round(p.stat().st_size / 1e6, 1) for p in sorted(folder.iterdir())},
        "index_settings": engine.index.params,
    }

    records = [json.loads(line) for line in
               storage.fetch(manifest_uri, "/tmp/queries.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    records = [r for r in records if r.get("captions")]
    records = records[::max(1, len(records) // n)][:n]
    encode_ms, search_ms, rank_of_own_photo, examples = [], [], [], []
    for i, rec in enumerate(records):
        caption = str(rec["captions"][0])
        t0 = time.perf_counter()
        vector = engine.encoder.encode_texts([caption])
        t1 = time.perf_counter()
        hits = engine.index.query(vector[0], 10)
        t2 = time.perf_counter()
        found = [h.rank for h in hits
                 if h.item.get("source") == source and str(h.item.get("image_id")) == str(rec["image_id"])]
        rank_of_own_photo.append(found[0] if found else 0)
        if i >= 5:                                   # the first calls warm the model up
            encode_ms.append((t1 - t0) * 1000)
            search_ms.append((t2 - t1) * 1000)
        if i < 3:
            examples.append({"query": caption, "own_photo_rank": found[0] if found else None,
                             "top3": [{"source": h.item.get("source"), "image_id": h.item.get("image_id"),
                                       "score": round(h.score, 4)} for h in hits[:3]]})
    ranks = np.asarray(rank_of_own_photo)
    out.update({
        "queries": {"set": source, "captions": len(records)},
        "own_photo_in_top": {f"top{k}": round(100 * float(((ranks > 0) & (ranks <= k)).mean()), 1) for k in (1, 5, 10)},
        "encode_text_ms": percentiles(encode_ms), "index_search_ms": percentiles(search_ms),
        "peak_rss_mb_after_queries": peak_rss_mb(), "examples": examples,
    })
    print("CHECK_RESULT " + json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
