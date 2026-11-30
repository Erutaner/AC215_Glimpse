"""Grow the photo collection and measure what scale does to search (Milestone 4).

    python -m search_service.scale \\
        --base gs://glimpse-512102-data/indexes/ms3-siglip-b16-r64-30k \\
        --part gs://glimpse-512102-data/indexes/ms4-parts/coco2017_val2017 --part ... \\
        --queries textcaps_dev=gs://.../development.jsonl --queries coco_karpathy5k=gs://.../coco.jsonl \\
        --sizes 0,100000,200000 \\
        --out gs://glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k

Every bundle written by `build_index` keeps the raw image vectors, so growing the
collection does not embed anything twice:

1. merge     the base bundle's photos first (their positions do not change),
             then each part in the order given. A photo is identified by its
             dataset family and image id, so the same COCO photo arriving from
             two sets is kept once.
2. queries   every caption of the held-out sets is encoded once with the
             bundle's text encoder; the true photo of each caption is known.
3. scale     for each collection size (a prefix of the merged order, so the
             first size is exactly the base collection): build time and size
             of the HNSW index, single-query latency of exact search and of
             HNSW at several efSearch values, how many of the exact top 10
             HNSW returns, and labelled Recall@1/5/10 with exact search and
             through HNSW.
4. growth    append a batch to an existing index instead of rebuilding it,
             check the new photos can be found, then send the same batch again
             to see what a retried upload does.
5. bundle    index.faiss, items.jsonl, text_encoder.pt, embeddings.npy and
             bundle.json in the format the search service loads, plus
             collection.json (what the collection contains: version, counts
             per source, duplicate handling, held-out sets), scale_report.json
             and scale_report.md.

All timings are taken in this one process on this one machine, so the sizes
are compared on the same hardware.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import os
import platform
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import logs, storage
from .index import SearchIndex

log = logging.getLogger("glimpse.search.scale")

KS = (1, 5, 10)


# ------------------------------------------------------------------------ merge

def photo_key(item: dict) -> str:
    """Identity of a photo across sets: 'coco:42', 'textcaps:0000599864fd15b3'."""
    family = str(item["source"]).split("_")[0]
    image_id = str(item["image_id"])
    if family.startswith("coco"):
        return f"coco:{int(image_id.split('_')[-1])}"
    return f"{family}:{image_id}"


def merge(base_items: list[dict], base_vectors: np.ndarray,
          parts: list[tuple[list[dict], np.ndarray]]) -> tuple[list[dict], np.ndarray, dict]:
    """Base photos first, then the parts; a photo already present is dropped."""
    if len(base_items) != len(base_vectors):
        raise ValueError("base: items and vectors differ in length")
    items = [dict(it) for it in base_items]
    seen = {photo_key(it) for it in items}
    if len(seen) != len(items):
        raise ValueError("the base collection itself contains a photo twice")
    blocks = [np.asarray(base_vectors, dtype=np.float32)]
    dropped: Counter = Counter()
    added: Counter = Counter()
    for part_items, part_vectors in parts:
        if len(part_items) != len(part_vectors):
            raise ValueError("part: items and vectors differ in length")
        keep = []
        for pos, it in enumerate(part_items):
            key = photo_key(it)
            if key in seen:
                dropped[it["source"]] += 1
                continue
            seen.add(key)
            keep.append(pos)
            items.append(dict(it))
            added[it["source"]] += 1
        blocks.append(np.asarray(part_vectors, dtype=np.float32)[keep])
    vectors = np.ascontiguousarray(np.concatenate(blocks))
    for pos, it in enumerate(items):
        it["id"] = pos                 # position in the index; changes if the collection is rebuilt in another order
        it["key"] = photo_key(it)      # identity of the photo; never changes
    report = {"base_photos": len(base_items), "added_per_source": dict(added),
              "duplicates_dropped_per_source": dict(dropped), "unique_photos": len(items)}
    return items, vectors, report


def collection_manifest(name: str, items: list[dict], merge_report: dict, data_versions: dict,
                        held_out: dict[str, dict]) -> dict:
    """What the collection contains, so that anyone can check a copy against it.

    The version is a hash of the sorted photo keys: the same set of photos has
    the same version in whatever order it was put together.
    """
    keys = sorted(photo_key(it) for it in items)
    digest = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
    per_source = Counter(it["source"] for it in items)
    sources = {}
    for source, photos in per_source.items():
        versions = data_versions.get(source, [])
        sources[source] = {"photos": photos,
                           "role": "held-out queries" if source in held_out else "gallery only",
                           "manifests": versions if isinstance(versions, list) else [versions]}
    return {
        "collection": name,
        "version": digest[:16],
        "photo_keys_sha256": digest,
        "unique_photos": len(items),
        "identity": {"key": "<dataset family>:<image id>, stored as `key` in items.jsonl",
                     "families": dict(Counter(k.split(":")[0] for k in keys)),
                     "note": "all COCO sets share one family because they share one id space: a COCO photo "
                             "that arrives from two sets has one key"},
        "sources": sources,
        "duplicates": {"rule": "a photo whose key is already in the collection is not added; "
                               "photos already present keep their position",
                       "dropped_per_source": merge_report["duplicates_dropped_per_source"]},
        "held_out": held_out,
    }


def embedding_stats(uri: str, meta: dict) -> dict:
    """How fast one bundle's photos were embedded, from the numbers its build job recorded."""
    stats = meta.get("stats", {})
    run = stats.get("throughput", {})
    return {"bundle": meta.get("name") or Path(uri.rstrip("/")).name, "photos": meta.get("photos"),
            "device": stats.get("device"), "failed": run.get("failed"),
            "seconds": run.get("seconds_total"), "images_per_second": run.get("images_per_second")}


# ---------------------------------------------------------------------- queries

def read_captions(manifest: Path, source: str, position: dict[str, int]) -> tuple[list[str], np.ndarray]:
    """Captions of one held-out manifest and, for each, where its photo sits in the collection."""
    captions, truth = [], []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = photo_key({"source": source, "image_id": rec.get("image_id")})
        if key not in position:
            raise ValueError(f"{source}: photo {rec.get('image_id')} of the query set is not in the collection")
        for caption in rec.get("captions") or []:
            captions.append(str(caption))
            truth.append(position[key])
    return captions, np.asarray(truth, dtype=np.int64)


# --------------------------------------------------------------------- measures

def recall_from_ranks(ranks: np.ndarray) -> dict:
    return {f"R@{k}": round(100 * float((ranks <= k).mean()), 2) for k in KS}


def exact_ranks(gallery: np.ndarray, queries: np.ndarray, truth: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Rank of the true photo for every query, by brute force over the whole gallery."""
    ranks = np.empty(len(queries), dtype=np.int64)
    for s in range(0, len(queries), chunk):
        sims = queries[s:s + chunk] @ gallery.T
        true = sims[np.arange(len(sims)), truth[s:s + chunk]]
        ranks[s:s + chunk] = (sims > true[:, None]).sum(axis=1) + 1
    return ranks


def hits_in_top(found: np.ndarray, truth: np.ndarray) -> dict:
    """Recall@k from the positions an index returned (one row of top-k per query)."""
    match = found == truth[:, None]
    return {f"R@{k}": round(100 * float(match[:, :k].any(axis=1).mean()), 2) for k in KS}


@contextlib.contextmanager
def one_thread():
    """Time single queries on one core: what one request costs, without thread-pool effects."""
    import faiss

    before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(before)


def latency_ms(search, queries: np.ndarray, warmup: int = 50) -> dict:
    """Latency of `search(one_row)` for one query at a time on one core, in milliseconds."""
    with one_thread():
        for q in queries[:warmup]:
            search(q[None, :])
        times = []
        for q in queries:
            t = time.perf_counter()
            search(q[None, :])
            times.append((time.perf_counter() - t) * 1000)
    arr = np.asarray(times)
    return {"queries": int(len(arr)), "p50": round(float(np.percentile(arr, 50)), 3),
            "p95": round(float(np.percentile(arr, 95)), 3), "mean": round(float(arr.mean()), 3)}


def build_hnsw(vectors: np.ndarray, m: int, ef_construction: int):
    import faiss

    index = faiss.IndexHNSWFlat(vectors.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    t = time.perf_counter()
    index.add(vectors)
    return index, time.perf_counter() - t


def overlap(found: np.ndarray, truth: np.ndarray) -> float:
    """Share of the exact top-k that the approximate search also returned."""
    same = sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(found, truth))
    return same / truth.size


def measure_size(vectors: np.ndarray, probe: np.ndarray, labelled: dict[str, tuple[np.ndarray, np.ndarray]],
                 ef_values: list[int], m: int, ef_construction: int, ef_default: int,
                 latency_queries: int = 500) -> dict:
    """Everything the comparison table needs for one collection size.

    `ef_default` is always measured, whether or not it is among `ef_values`.
    """
    import faiss

    n, dim = vectors.shape
    k = min(10, n)
    ef_values = sorted(set(ef_values) | {ef_default})
    for source, (_, truth) in labelled.items():
        if truth.max() >= n:
            raise ValueError(f"{source}: a query's photo lies outside the first {n} photos")
    flat = faiss.IndexFlatIP(dim)
    flat.add(vectors)
    exact_top = flat.search(probe, k)[1]
    hnsw, build_seconds = build_hnsw(vectors, m, ef_construction)

    out = {
        "photos": int(n),
        "exact": {"index_bytes": int(n * dim * 4),
                  "latency_ms": latency_ms(lambda q: flat.search(q, k), probe[:latency_queries])},
        "hnsw": {"M": m, "ef_construction": ef_construction, "build_seconds": round(build_seconds, 2),
                 "index_bytes": int(faiss.serialize_index(hnsw).nbytes), "by_ef_search": {}},
        "labelled": {source: {"queries": int(len(queries)),
                              "exact": recall_from_ranks(exact_ranks(vectors, queries, truth)), "hnsw": {}}
                     for source, (queries, truth) in labelled.items()},
    }
    for ef in ef_values:
        hnsw.hnsw.efSearch = max(ef, k)
        out["hnsw"]["by_ef_search"][str(ef)] = {
            "agreement_top10": round(overlap(hnsw.search(probe, k)[1], exact_top), 4),
            "latency_ms": latency_ms(lambda q: hnsw.search(q, k), probe[:latency_queries]),
        }
        # The same setting on the labelled task: how often the true photo is still in the top k.
        for source, (queries, truth) in labelled.items():
            out["labelled"][source]["hnsw"][str(ef)] = hits_in_top(hnsw.search(queries, k)[1], truth)
    return out


def new_photos(collection: list[dict], incoming: list[dict]) -> list[dict]:
    """The incoming photos that the collection does not hold yet (by photo key)."""
    known = {photo_key(it) for it in collection}
    fresh = []
    for it in incoming:
        key = photo_key(it)
        if key not in known:
            known.add(key)
            fresh.append(it)
    return fresh


def growth_experiment(vectors: np.ndarray, items: list[dict], probe: np.ndarray, m: int, ef_construction: int,
                      ef_default: int, batch: int = 10000, sample: int = 1000) -> dict:
    """Append a batch to an index, then replay the same batch (a retried upload)."""
    import faiss

    n = len(vectors)
    batch = max(1, min(batch, n // 5))
    old, new = vectors[:n - batch], vectors[n - batch:]
    k = min(10, n)

    index, base_seconds = build_hnsw(old, m, ef_construction)
    index.hnsw.efSearch = max(ef_default, k)
    t = time.perf_counter()
    index.add(new)
    append_seconds = time.perf_counter() - t

    rng = np.random.default_rng(215)
    picks = rng.choice(batch, size=min(sample, batch), replace=False)
    wanted = (n - batch) + picks
    found = index.search(np.ascontiguousarray(new[picks]), k)[1]
    searchable = float((found[:, 0] == wanted).mean())

    flat = faiss.IndexFlatIP(vectors.shape[1])
    flat.add(vectors)
    exact_top = flat.search(probe, k)[1]
    agreement_after_append = overlap(index.search(probe, k)[1], exact_top)
    fresh, rebuild_seconds = build_hnsw(vectors, m, ef_construction)
    fresh.hnsw.efSearch = max(ef_default, k)
    agreement_fresh = overlap(fresh.search(probe, k)[1], exact_top)

    # The same batch arrives a second time. The index has no notion of identity:
    index.add(new)
    found = index.search(np.ascontiguousarray(new[picks]), k)[1]
    twice = float(np.mean([(row == w).any() and (row == w + batch).any() for row, w in zip(found, wanted)]))

    # ... so identity has to be checked before adding, with the stable photo key.
    would_add = new_photos(items, items[n - batch:])

    return {
        "batch_photos": int(batch), "collection_before": int(n - batch),
        "build_before_seconds": round(base_seconds, 2), "append_seconds": round(append_seconds, 2),
        "append_photos_per_second": round(batch / max(append_seconds, 1e-9), 1),
        "full_rebuild_seconds": round(rebuild_seconds, 2),
        "appended_photos_found_first": round(searchable, 4),
        "agreement_top10_after_append": round(agreement_after_append, 4),
        "agreement_top10_fresh_build": round(agreement_fresh, 4),
        "replay_without_check": {"index_size": int(index.ntotal), "expected_size": int(n),
                                 "queries_returning_the_photo_twice": round(twice, 4)},
        "replay_with_key_check": {"photos_added": len(would_add)},
    }


# ------------------------------------------------------------------------ report

def _mb(n: int) -> str:
    return f"{n / 1e6:.0f} MB"


def markdown(report: dict, ef_default: int) -> str:
    sizes = report["sizes"]
    head = "| Measure | " + " | ".join(f"{s['photos']:,} photos" for s in sizes) + " |"
    rule = "|---|" + "---|" * len(sizes)

    def row(label: str, pick) -> str:
        return f"| {label} | " + " | ".join(str(pick(s)) for s in sizes) + " |"

    lines = [f"# Scale study: {report['bundle']}", "",
             f"Hardware: {report['hardware']['machine']}, {report['hardware']['cpus']} CPUs. "
             f"HNSW M={report['hnsw']['M']}, efConstruction={report['hnsw']['ef_construction']}; the service "
             f"searches with efSearch={ef_default}. Latency is one query at a time on one core, top 10, "
             f"{sizes[0]['exact']['latency_ms']['queries']} queries. Every size is a prefix of the same "
             f"collection, measured in one process.", ""]
    c = report.get("collection")
    if c:
        lines += ["## Collection", "",
                  f"{c['unique_photos']:,} unique photos, version `{c['version']}`. A photo is identified by "
                  f"`<dataset family>:<image id>`; a photo whose key is already present is not added "
                  f"({sum(c['duplicates']['dropped_per_source'].values()):,} dropped in this build).", "",
                  "| Source | Photos | Role |", "|---|---|---|"]
        lines += [f"| {source} | {v['photos']:,} | {v['role']} |" for source, v in c["sources"].items()]
        lines.append("")
    if report.get("embedding"):
        lines += ["## Embedding the photos", "",
                  "Image embedding ran once per bundle on a Vertex AI GPU job; the numbers are the ones each "
                  "job recorded (download, decode and image encoder together).", "",
                  "| Bundle | Photos | GPU | Failed | Seconds | Images/s |", "|---|---|---|---|---|---|"]
        lines += ["| {bundle} | {photos:,} | {device} | {failed} | {seconds} | {images_per_second} |".format(**e)
                  for e in report["embedding"]]
        lines.append("")
    lines += ["## Index", "", head, rule,
             row("HNSW build time (s)", lambda s: s["hnsw"]["build_seconds"]),
             row("HNSW index size", lambda s: _mb(s["hnsw"]["index_bytes"])),
             row("Exact (flat) index size", lambda s: _mb(s["exact"]["index_bytes"])),
             row("Exact search latency p50 / p95 (ms)",
                 lambda s: f"{s['exact']['latency_ms']['p50']} / {s['exact']['latency_ms']['p95']}")]
    for ef in report["ef_search_values"]:
        lines.append(row(f"HNSW efSearch={ef}: latency p50 / p95 (ms)",
                         lambda s, ef=ef: "{p50} / {p95}".format(**s["hnsw"]["by_ef_search"][str(ef)]["latency_ms"])))
    for ef in report["ef_search_values"]:
        lines.append(row(f"HNSW efSearch={ef}: share of exact top 10 found",
                         lambda s, ef=ef: s["hnsw"]["by_ef_search"][str(ef)]["agreement_top10"]))
    lines += ["", "## Labelled retrieval: is the caption's own photo in the top 5?", "",
              "Text-to-image Recall@5 (%) of the held-out captions against the whole collection. \"Exact\" shows "
              "what a larger collection costs by itself; the HNSW rows show what the approximate index costs on "
              "top of that.", "", head, rule]
    for source in sizes[0]["labelled"]:
        n_q = sizes[0]["labelled"][source]["queries"]
        lines.append(row(f"{source} ({n_q:,} captions): exact",
                         lambda s, source=source: s["labelled"][source]["exact"]["R@5"]))
        for ef in report["ef_search_values"]:
            lines.append(row(f"{source}: HNSW efSearch={ef}",
                             lambda s, source=source, ef=ef: s["labelled"][source]["hnsw"][str(ef)]["R@5"]))
    g = report.get("growth")
    if g:
        lines += ["", "## Appending to an existing index", "",
                  f"- Appending {g['batch_photos']:,} photos to an index of {g['collection_before']:,} took "
                  f"{g['append_seconds']} s ({g['append_photos_per_second']} photos/s); rebuilding everything "
                  f"takes {g['full_rebuild_seconds']} s.",
                  f"- Appended photos found as their own nearest neighbour: "
                  f"{100 * g['appended_photos_found_first']:.1f}%.",
                  f"- Share of exact top 10 found after appending: {g['agreement_top10_after_append']} "
                  f"(a fresh build: {g['agreement_top10_fresh_build']}).",
                  f"- The same batch sent again without a check grows the index to "
                  f"{g['replay_without_check']['index_size']:,} entries instead of "
                  f"{g['replay_without_check']['expected_size']:,}, and "
                  f"{100 * g['replay_without_check']['queries_returning_the_photo_twice']:.1f}% of those photos "
                  f"come back twice in a top 10.",
                  f"- With a check on the photo key before adding, the replay adds "
                  f"{g['replay_with_key_check']['photos_added']} photos."]
    return "\n".join(lines) + "\n"


# -------------------------------------------------------------------------- main

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m search_service.scale", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", required=True, help="bundle folder to grow (gs://... or a path)")
    p.add_argument("--part", action="append", default=[], help="bundle folder with photos to add; repeat")
    p.add_argument("--queries", action="append", default=[], metavar="SOURCE=URI",
                   help="held-out manifest whose captions are the labelled queries; repeat")
    p.add_argument("--sizes", default="0", help="collection sizes to measure besides the base; 0 = everything")
    p.add_argument("--ef-search", default="16,32,64,128,256,512,1024,2048,4096", help="efSearch values to measure")
    p.add_argument("--ef-search-serve", type=int, default=0,
                   help="efSearch the written bundle tells the service to use (default: the base bundle's)")
    p.add_argument("--probe-queries", type=int, default=2000, help="queries for latency and agreement")
    p.add_argument("--growth-batch", type=int, default=10000, help="photos appended in the growth experiment; 0 = skip")
    p.add_argument("--out", required=True, help="bundle folder to write")
    p.add_argument("--no-embeddings", action="store_true", help="do not write embeddings.npy")
    p.add_argument("--m", type=int, default=0, help="HNSW M to build with (default: the base bundle's)")
    p.add_argument("--ef-construction", type=int, default=0,
                   help="HNSW efConstruction to build with (default: the base bundle's)")
    p.add_argument("--report-only", action="store_true",
                   help="measure and write scale_report.json/.md only, no bundle (for trying other index settings)")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)
    args.query_specs = {}
    for item in args.queries:
        name, _, uri = item.partition("=")
        if not uri:
            p.error(f"--queries {item!r} must look like SOURCE=URI")
        args.query_specs[name] = uri
    args.ef_values = [int(x) for x in args.ef_search.split(",") if x.strip()]
    return args


def _load_bundle(uri: str, work: Path, need_vectors: bool = True) -> tuple[dict, list[dict], np.ndarray | None]:
    work.mkdir(parents=True, exist_ok=True)
    meta = json.loads(storage.fetch(storage.join(uri, "bundle.json"), work / "bundle.json").read_text())
    with storage.fetch(storage.join(uri, "items.jsonl"), work / "items.jsonl").open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    vectors = np.load(storage.fetch(storage.join(uri, "embeddings.npy"), work / "embeddings.npy")) \
        if need_vectors else None
    return meta, items, vectors


def run(args: argparse.Namespace, work: Path) -> dict:
    import faiss

    from .model import load_encoder

    t0 = time.perf_counter()
    base_meta, base_items, base_vectors = _load_bundle(args.base, work / "base")
    index_cfg = base_meta["index"]
    m = args.m or index_cfg["M"]
    ef_construction = args.ef_construction or index_cfg["ef_construction"]
    ef_default = args.ef_search_serve or index_cfg["ef_search"]
    parts, data_versions = [], dict(base_meta.get("data", {}))
    embedding = [embedding_stats(args.base, base_meta)]
    for n, uri in enumerate(args.part):
        meta, items, vectors = _load_bundle(uri, work / f"part{n}")
        embedding.append(embedding_stats(uri, meta))
        if meta["model"]["checkpoint_sha256"] != base_meta["model"]["checkpoint_sha256"]:
            raise SystemExit(f"{uri} was embedded with another checkpoint than the base")
        parts.append((items, vectors))
        for source, version in meta.get("data", {}).items():
            if source not in base_meta.get("data", {}):      # a new set may arrive in several shards
                data_versions.setdefault(source, []).append(version)
        log.info("part %s: %d photos", uri, len(items), extra={"event": "part", "photos": len(items)})
    items, vectors, merge_report = merge(base_items, base_vectors, parts)
    del parts, base_vectors
    log.info("merged collection: %d unique photos", len(items), extra={"event": "merged", **merge_report})

    text_encoder_file = storage.fetch(storage.join(args.base, "text_encoder.pt"), work / "text_encoder.pt")
    encoder = load_encoder(base_meta["model"]["name"], text_encoder_file, device=args.device, text_only=True)
    position = {photo_key(it): pos for pos, it in enumerate(items)}
    labelled, held_out, text_seconds, n_captions = {}, {}, 0.0, 0
    for source, uri in args.query_specs.items():
        local = storage.fetch(uri, work / "queries" / f"{source}.jsonl")
        captions, truth = read_captions(local, source, position)
        held_out[source] = {"manifest": uri, "sha256": hashlib.sha256(local.read_bytes()).hexdigest(),
                            "photos": int(len(np.unique(truth))), "captions": len(captions)}
        t = time.perf_counter()
        labelled[source] = (np.ascontiguousarray(encoder.encode_texts(captions), dtype=np.float32), truth)
        text_seconds += time.perf_counter() - t
        n_captions += len(captions)
    collection = collection_manifest(Path(args.out.rstrip("/")).name, items, merge_report, data_versions, held_out)
    rng = np.random.default_rng(215)
    pool = np.concatenate([q for q, _ in labelled.values()]) if labelled else vectors
    probe = np.ascontiguousarray(pool[rng.choice(len(pool), size=min(args.probe_queries, len(pool)), replace=False)])

    wanted = [len(base_items)] + [int(s) or len(items) for s in args.sizes.split(",") if s.strip()]
    sizes = sorted({min(max(s, len(base_items)), len(items)) for s in wanted})
    report = {
        "bundle": Path(args.out.rstrip("/")).name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {"machine": os.environ.get("GLIMPSE_MACHINE", platform.machine()), "cpus": os.cpu_count(),
                     "faiss_threads": faiss.omp_get_max_threads(), "faiss": faiss.__version__,
                     "device_for_text": encoder.device},
        "hnsw": {"M": m, "ef_construction": ef_construction, "ef_search_default": ef_default},
        "ef_search_values": sorted(set(args.ef_values) | {ef_default}),
        "merge": merge_report,
        "collection": collection,
        "embedding": [e for e in embedding if e["images_per_second"] is not None],   # a merged base has none
        "queries": {"captions": n_captions, "sets": {s: int(len(q)) for s, (q, _) in labelled.items()},
                    "probe": int(len(probe)),
                    "text_encoder_captions_per_second": round(n_captions / max(text_seconds, 1e-9), 1)},
        "sizes": [],
    }
    for n in sizes:
        t = time.perf_counter()
        report["sizes"].append(measure_size(vectors[:n], probe, labelled, args.ef_values, m, ef_construction,
                                            ef_default))
        log.info("measured %d photos in %.0fs", n, time.perf_counter() - t, extra={"event": "size", "photos": n})
    if args.growth_batch:
        report["growth"] = growth_experiment(vectors, items, probe, m, ef_construction, ef_default,
                                             batch=args.growth_batch)

    out_dir = work / "bundle"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        _write_bundle(out_dir, args, report, collection, base_meta, data_versions, merge_report, items, vectors,
                      text_encoder_file, (m, ef_construction, ef_default), t0)
    (out_dir / "scale_report.json").write_text(json.dumps(report, indent=2))
    (out_dir / "scale_report.md").write_text(markdown(report, ef_default), encoding="utf-8")
    for f in sorted(out_dir.iterdir()):
        storage.put(f, storage.join(args.out, f.name))
    log.info("%s written to %s", "report" if args.report_only else "bundle", args.out,
             extra={"event": "done", "out": args.out})
    return report


def _write_bundle(out_dir: Path, args: argparse.Namespace, report: dict, collection: dict, base_meta: dict,
                  data_versions: dict, merge_report: dict, items: list[dict], vectors: np.ndarray,
                  text_encoder_file: Path, hnsw: tuple[int, int, int], t0: float) -> None:
    """The files the search service loads, plus collection.json."""
    m, ef_construction, ef_default = hnsw
    index = SearchIndex.build(vectors, items, m=m, ef_construction=ef_construction, ef_search=ef_default)
    index.save(out_dir)
    (out_dir / "text_encoder.pt").write_bytes(text_encoder_file.read_bytes())
    if not args.no_embeddings:
        np.save(out_dir / "embeddings.npy", vectors)
    full = report["sizes"][-1]
    bundle = {
        "name": report["bundle"], "created": report["created"], "model": base_meta["model"],
        "photos": len(items), "photos_per_source": dict(Counter(it["source"] for it in items)),
        "data": data_versions,
        "collection": {"file": "collection.json", "version": collection["version"]},
        "index": {"file": "index.faiss", "items": "items.jsonl", **index.params},
        "text_encoder": "text_encoder.pt",
        "stats": {"device": report["hardware"]["device_for_text"],
                  "index": {**index.params,
                            "recall@10_vs_exact": full["hnsw"]["by_ef_search"].get(str(ef_default), {}).get(
                                "agreement_top10"),
                            "query_latency_ms": full["hnsw"]["by_ef_search"].get(str(ef_default), {}).get(
                                "latency_ms")},
                  "retrieval": {s: {"whole_collection": v["exact"]} for s, v in full["labelled"].items()},
                  "merge": merge_report, "scale_report": "scale_report.json",
                  "seconds_total": round(time.perf_counter() - t0, 1)},
        "provenance": {"git_sha": os.environ.get("GLIMPSE_GIT_SHA", ""), "image": os.environ.get("GLIMPSE_IMAGE", ""),
                       "python": platform.python_version(), "base": args.base, "parts": list(args.part),
                       "args": {k: v for k, v in vars(args).items() if k not in {"query_specs", "ef_values"}}},
    }
    (out_dir / "bundle.json").write_text(json.dumps(bundle, indent=2))
    (out_dir / "collection.json").write_text(json.dumps(collection, indent=2))


def main(argv=None) -> int:
    logs.setup()
    args = parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="glimpse-scale-") as tmp:
        report = run(args, Path(tmp))
    print(markdown(report, report["hnsw"]["ef_search_default"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
