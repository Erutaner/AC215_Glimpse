"""The scale study on small synthetic collections: no model, no cloud."""

from __future__ import annotations

import json

import numpy as np
import pytest

from search_service import scale

DIM = 32


def unit(rng: np.random.Generator, n: int) -> np.ndarray:
    x = rng.standard_normal((n, DIM)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def photos(source: str, ids: list) -> list[dict]:
    return [{"id": i, "image_id": str(v), "source": source, "image_url": f"https://example.org/{source}/{v}.jpg",
             "caption": ""} for i, v in enumerate(ids)]


def test_photo_key_joins_coco_sets_and_keeps_others_apart():
    assert scale.photo_key({"source": "coco_karpathy5k", "image_id": "42"}) == "coco:42"
    assert scale.photo_key({"source": "coco2017_train", "image_id": "000000000042"}) == "coco:42"
    assert scale.photo_key({"source": "textcaps_dev", "image_id": "00a1"}) == "textcaps:00a1"
    assert scale.photo_key({"source": "textcaps_train", "image_id": "00a1"}) == "textcaps:00a1"


def test_merge_keeps_base_positions_and_drops_photos_already_present():
    rng = np.random.default_rng(0)
    base_items, base_vectors = photos("coco_karpathy5k", [1, 2, 3]), unit(rng, 3)
    part_items, part_vectors = photos("coco2017_train", [3, 4, 5, 4]), unit(rng, 4)
    items, vectors, report = scale.merge(base_items, base_vectors, [(part_items, part_vectors)])
    assert [scale.photo_key(it) for it in items] == ["coco:1", "coco:2", "coco:3", "coco:4", "coco:5"]
    assert [it["id"] for it in items] == [0, 1, 2, 3, 4]
    assert [it["key"] for it in items] == ["coco:1", "coco:2", "coco:3", "coco:4", "coco:5"]
    assert "key" not in base_items[0]                                 # the caller's items are not modified
    assert np.array_equal(vectors[:3], base_vectors)                  # base photos stay where they were
    assert np.array_equal(vectors[3:], part_vectors[[1, 2]])
    assert report == {"base_photos": 3, "added_per_source": {"coco2017_train": 2},
                      "duplicates_dropped_per_source": {"coco2017_train": 2}, "unique_photos": 5}


def test_merge_rejects_mismatched_lengths():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        scale.merge(photos("textcaps_train", ["a", "b"]), unit(rng, 3), [])


def test_collection_manifest_counts_sources_and_its_version_ignores_order():
    rng = np.random.default_rng(0)
    base = photos("textcaps_val", ["a", "b"]) + photos("coco_karpathy5k", [1])
    part = photos("coco2017_train2017", [1, 2, 3])
    items, _, report = scale.merge(base, unit(rng, 3), [(part, unit(rng, 3))])
    versions = {"textcaps_val": {"uri": "val.jsonl", "sha256": "v", "images": 2},
                "coco_karpathy5k": {"uri": "coco.jsonl", "sha256": "c", "images": 1},
                "coco2017_train2017": [{"uri": "part00.jsonl", "sha256": "p", "images": 3}]}
    held_out = {"coco_karpathy5k": {"manifest": "coco.jsonl", "sha256": "c", "photos": 1, "captions": 5}}
    m = scale.collection_manifest("demo", items, report, versions, held_out)
    assert m["unique_photos"] == 5 and m["identity"]["families"] == {"coco": 3, "textcaps": 2}
    assert m["sources"]["coco2017_train2017"] == {"photos": 2, "role": "gallery only",
                                                  "manifests": versions["coco2017_train2017"]}
    assert m["sources"]["coco_karpathy5k"]["role"] == "held-out queries"
    assert m["sources"]["textcaps_val"]["manifests"] == [versions["textcaps_val"]]
    assert m["duplicates"]["dropped_per_source"] == {"coco2017_train2017": 1}
    assert len(m["version"]) == 16 and m["photo_keys_sha256"].startswith(m["version"])
    again = scale.collection_manifest("demo", items[::-1], report, versions, held_out)
    assert again["version"] == m["version"]                           # same photos, other order
    fewer = scale.collection_manifest("demo", items[:-1], report, versions, held_out)
    assert fewer["version"] != m["version"]


def test_embedding_stats_reads_what_the_build_job_recorded():
    meta = {"photos": 40670, "stats": {"device": "Tesla T4", "throughput": {
        "failed": 0, "seconds_total": 483.73, "images_per_second": 84.1}}}
    expected = {"bundle": "coco2017_test2017.part00", "photos": 40670, "device": "Tesla T4", "failed": 0,
                "seconds": 483.73, "images_per_second": 84.1}
    assert scale.embedding_stats("gs://bucket/indexes/ms4-parts/coco2017_test2017.part00/", meta) == expected
    assert scale.embedding_stats("gs://bucket/elsewhere", {**meta, "name": "coco2017_test2017.part00"}) == expected


def test_read_captions_points_every_caption_at_its_photo(tmp_path):
    items = photos("textcaps_train", ["x"]) + photos("coco_karpathy5k", [7, 9])
    position = {scale.photo_key(it): pos for pos, it in enumerate(items)}
    manifest = tmp_path / "coco.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in [
        {"image_id": "9", "image": "a.jpg", "captions": ["nine a", "nine b"]},
        {"image_id": "7", "image": "b.jpg", "captions": ["seven"]}]), encoding="utf-8")
    captions, truth = scale.read_captions(manifest, "coco_karpathy5k", position)
    assert captions == ["nine a", "nine b", "seven"] and truth.tolist() == [2, 2, 1]
    manifest.write_text(json.dumps({"image_id": "8", "image": "c.jpg", "captions": ["missing"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="not in the collection"):
        scale.read_captions(manifest, "coco_karpathy5k", position)


def test_exact_ranks_and_top_k_hits_agree_on_recall():
    rng = np.random.default_rng(1)
    gallery = unit(rng, 200)
    truth = rng.choice(200, size=50, replace=False)
    queries = gallery[truth] + 0.05 * unit(rng, 50)
    queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    ranks = scale.exact_ranks(gallery, queries, truth)
    assert scale.recall_from_ranks(ranks)["R@1"] == 100.0
    top = np.argsort(-(queries @ gallery.T), axis=1)[:, :10]
    assert scale.hits_in_top(top, truth) == scale.recall_from_ranks(ranks)


def test_measure_size_reports_every_row_of_the_table():
    rng = np.random.default_rng(2)
    vectors = unit(rng, 600)
    truth = rng.choice(600, size=40, replace=False)
    queries = np.ascontiguousarray(vectors[truth])
    out = scale.measure_size(vectors, queries, {"held_out": (queries, truth)}, ef_values=[8], m=8,
                             ef_construction=40, ef_default=64, latency_queries=20)
    assert out["photos"] == 600 and out["exact"]["index_bytes"] == 600 * DIM * 4
    assert out["hnsw"]["index_bytes"] > out["exact"]["index_bytes"]          # vectors plus the graph
    assert set(out["hnsw"]["by_ef_search"]) == {"8", "64"}                   # the service's setting is always measured
    low, high = out["hnsw"]["by_ef_search"]["8"], out["hnsw"]["by_ef_search"]["64"]
    assert 0 < low["agreement_top10"] <= high["agreement_top10"] <= 1
    assert high["latency_ms"]["p50"] > 0 and out["exact"]["latency_ms"]["queries"] == 20
    labelled = out["labelled"]["held_out"]
    assert labelled["exact"]["R@1"] == 100.0                                 # each query is its own photo
    assert set(labelled["hnsw"]) == {"8", "64"} and labelled["hnsw"]["64"]["R@10"] >= 90
    assert labelled["hnsw"]["8"]["R@5"] <= labelled["exact"]["R@5"]          # an approximate index cannot beat exact


def test_latency_is_timed_on_one_thread_and_the_setting_is_restored():
    import faiss

    faiss.omp_set_num_threads(2)
    seen = []
    scale.latency_ms(lambda q: seen.append(faiss.omp_get_max_threads()), np.zeros((3, DIM), np.float32), warmup=1)
    assert set(seen) == {1} and faiss.omp_get_max_threads() == 2


def test_measure_size_refuses_queries_whose_photo_is_outside_the_prefix():
    rng = np.random.default_rng(3)
    vectors = unit(rng, 100)
    with pytest.raises(ValueError, match="outside"):
        scale.measure_size(vectors[:50], vectors[:5], {"s": (vectors[:5], np.array([1, 2, 3, 4, 60]))},
                           ef_values=[16], m=8, ef_construction=40, ef_default=16, latency_queries=5)


def test_growth_experiment_finds_appended_photos_and_shows_the_replay_problem():
    rng = np.random.default_rng(4)
    vectors = unit(rng, 1000)
    items = photos("coco2017_train", list(range(1000)))
    g = scale.growth_experiment(vectors, items, np.ascontiguousarray(vectors[:100]), m=16, ef_construction=80,
                                ef_default=64, batch=100, sample=50)
    assert g["batch_photos"] == 100 and g["collection_before"] == 900
    assert g["appended_photos_found_first"] >= 0.95
    assert g["replay_without_check"] == {"index_size": 1100, "expected_size": 1000,
                                         "queries_returning_the_photo_twice":
                                             g["replay_without_check"]["queries_returning_the_photo_twice"]}
    assert g["replay_without_check"]["queries_returning_the_photo_twice"] >= 0.9
    assert g["replay_with_key_check"] == {"photos_added": 0}


def test_new_photos_keeps_only_unknown_keys_once():
    collection = photos("coco_karpathy5k", [1, 2])
    incoming = photos("coco2017_train", [2, 3, 3]) + photos("textcaps_val", ["2"])
    fresh = scale.new_photos(collection, incoming)
    assert [scale.photo_key(it) for it in fresh] == ["coco:3", "textcaps:2"]


def test_markdown_has_one_column_per_size():
    rng = np.random.default_rng(5)
    vectors = unit(rng, 400)
    truth = np.arange(20)
    labelled = {"held_out": (np.ascontiguousarray(vectors[:20]), truth)}
    sizes = [scale.measure_size(vectors[:n], vectors[:30], labelled, [16], 8, 40, 16, latency_queries=5)
             for n in (200, 400)]
    report = {"bundle": "demo", "hardware": {"machine": "test", "cpus": 2, "faiss_threads": 2},
              "hnsw": {"M": 8, "ef_construction": 40}, "ef_search_values": [16], "sizes": sizes,
              "growth": scale.growth_experiment(vectors, photos("coco2017_train", list(range(400))),
                                                np.ascontiguousarray(vectors[:30]), 8, 40, 16, batch=50, sample=20)}
    text = scale.markdown(report, 16)
    assert "| Measure | 200 photos | 400 photos |" in text
    assert "| held_out (20 captions): exact |" in text and "| held_out: HNSW efSearch=16 |" in text
    assert "Appending to an existing index" in text
    assert "## Collection" not in text and "## Embedding the photos" not in text

    items, _, merged = scale.merge(photos("coco_karpathy5k", [1, 2]), vectors[:2],
                                   [(photos("coco2017_train2017", [2, 3]), vectors[2:4])])
    report["collection"] = scale.collection_manifest("demo", items, merged, {}, {"coco_karpathy5k": {}})
    report["embedding"] = [{"bundle": "part00", "photos": 40670, "device": "Tesla T4", "failed": 0,
                            "seconds": 483.73, "images_per_second": 84.1}]
    text = scale.markdown(report, 16)
    assert "3 unique photos, version `" in text and "(1 dropped in this build)" in text
    assert "| coco_karpathy5k | 2 | held-out queries |" in text
    assert "| coco2017_train2017 | 1 | gallery only |" in text
    assert "| part00 | 40,670 | Tesla T4 | 0 | 483.73 | 84.1 |" in text


# ----------------------------------------------------------------- the whole run

def write_bundle(folder, encoder, source: str, ids: list, checkpoint: str = "abc") -> str:
    """A bundle folder as build_index writes it, with the fake encoder's vectors."""
    folder.mkdir(parents=True)
    items = [{"id": i, "image_id": str(v), "source": source, "image_url": f"https://example.org/{source}/{v}.jpg",
              "caption": f"photo of thing{source}{v} number{v}"} for i, v in enumerate(ids)]
    (folder / "items.jsonl").write_text("\n".join(json.dumps(it) for it in items), encoding="utf-8")
    np.save(folder / "embeddings.npy", encoder.encode_texts([it["caption"] for it in items]))
    (folder / "text_encoder.pt").write_bytes(b"not a real checkpoint")
    (folder / "bundle.json").write_text(json.dumps({
        "name": folder.name, "photos": len(items), "model": {"name": "fake", "checkpoint_sha256": checkpoint},
        "data": {source: {"uri": f"{source}.jsonl", "sha256": "0", "images": len(items)}},
        "index": {"M": 8, "ef_construction": 40, "ef_search": 16},
        "stats": {"device": "Tesla T4", "throughput": {"failed": 0, "seconds_total": 1.0,
                                                       "images_per_second": float(len(items))}}}))
    return str(folder)


@pytest.fixture
def bundles(tmp_path, encoder, monkeypatch):
    from search_service import model

    monkeypatch.setattr(model, "load_encoder", lambda *a, **k: encoder)
    base = write_bundle(tmp_path / "base", encoder, "coco_karpathy5k", list(range(60)))
    part = write_bundle(tmp_path / "part", encoder, "coco2017_train2017", list(range(55, 95)))   # 5 already in base
    queries = tmp_path / "queries.jsonl"
    queries.write_text("\n".join(json.dumps({"image_id": str(v), "image": f"{v}.jpg", "captions": [
        f"photo of thingcoco_karpathy5k{v} number{v}"]}) for v in range(60)), encoding="utf-8")
    return {"base": base, "part": part, "queries": f"coco_karpathy5k={queries}", "tmp": tmp_path}


def test_run_writes_a_bundle_the_service_can_load(bundles):
    from search_service.index import SearchIndex

    out = bundles["tmp"] / "grown"
    args = scale.parse_args(["--base", bundles["base"], "--part", bundles["part"], "--queries", bundles["queries"],
                             "--ef-search", "16,32", "--probe-queries", "20", "--growth-batch", "10",
                             "--out", str(out)])
    report = scale.run(args, bundles["tmp"] / "work")
    assert sorted(p.name for p in out.iterdir()) == [
        "bundle.json", "collection.json", "embeddings.npy", "index.faiss", "items.jsonl", "scale_report.json",
        "scale_report.md", "text_encoder.pt"]
    assert [s["photos"] for s in report["sizes"]] == [60, 95]
    assert report["sizes"][0]["labelled"]["coco_karpathy5k"]["exact"]["R@1"] == 100.0
    assert [e["bundle"] for e in report["embedding"]] == ["base", "part"]
    bundle = json.loads((out / "bundle.json").read_text())
    assert bundle["photos"] == 95 and bundle["photos_per_source"] == {"coco_karpathy5k": 60, "coco2017_train2017": 35}
    assert bundle["stats"]["merge"]["duplicates_dropped_per_source"] == {"coco2017_train2017": 5}
    collection = json.loads((out / "collection.json").read_text())
    assert collection["unique_photos"] == 95 and collection["version"] == bundle["collection"]["version"]
    assert collection["held_out"]["coco_karpathy5k"]["photos"] == 60
    index = SearchIndex.load(out, bundle["index"])
    assert index.size == 95 and index.items[60]["key"] == "coco:60" and index.items[60]["id"] == 60
    assert np.load(out / "embeddings.npy").shape == (95, 64)


def test_run_writes_the_serving_ef_search_it_was_given(bundles):
    out = bundles["tmp"] / "served"
    args = scale.parse_args(["--base", bundles["base"], "--part", bundles["part"], "--queries", bundles["queries"],
                             "--ef-search", "16", "--ef-search-serve", "48", "--probe-queries", "20",
                             "--growth-batch", "0", "--no-embeddings", "--out", str(out)])
    report = scale.run(args, bundles["tmp"] / "work")
    bundle = json.loads((out / "bundle.json").read_text())
    assert bundle["index"]["ef_search"] == 48 and report["hnsw"]["ef_search_default"] == 48
    assert bundle["stats"]["index"]["recall@10_vs_exact"] ==         report["sizes"][-1]["hnsw"]["by_ef_search"]["48"]["agreement_top10"]      # the stats describe that setting
    assert "searches with efSearch=48" in (out / "scale_report.md").read_text(encoding="utf-8")
    assert not (out / "embeddings.npy").exists()


def test_run_refuses_a_part_from_another_checkpoint(bundles, encoder):
    other = write_bundle(bundles["tmp"] / "other", encoder, "coco2017_test2017", [200, 201], checkpoint="xyz")
    args = scale.parse_args(["--base", bundles["base"], "--part", other, "--out", str(bundles["tmp"] / "o")])
    with pytest.raises(SystemExit, match="another checkpoint"):
        scale.run(args, bundles["tmp"] / "work")


def test_report_only_measures_other_index_settings_without_writing_a_bundle(bundles):
    out = bundles["tmp"] / "sweep"
    args = scale.parse_args(["--base", bundles["base"], "--queries", bundles["queries"], "--ef-search", "64",
                             "--m", "16", "--ef-construction", "80", "--growth-batch", "0", "--report-only",
                             "--probe-queries", "20", "--out", str(out)])
    report = scale.run(args, bundles["tmp"] / "work")
    assert sorted(p.name for p in out.iterdir()) == ["scale_report.json", "scale_report.md"]
    assert report["hnsw"] == {"M": 16, "ef_construction": 80, "ef_search_default": 16}
    assert report["sizes"][0]["hnsw"]["M"] == 16 and set(report["sizes"][0]["hnsw"]["by_ef_search"]) == {"16", "64"}
    assert "growth" not in report
