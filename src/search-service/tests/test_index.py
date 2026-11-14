import numpy as np
import pytest

from search_service.index import SearchIndex, exact_search, query_latency_ms, recall_at_k_vs_exact


def test_query_finds_matching_caption(small_index, encoder):
    hits = small_index.query(encoder.encode_texts(["red bus on a street"])[0], k=3)
    assert hits[0].item["caption"] == "a red double decker bus on a street"
    assert [h.rank for h in hits] == [1, 2, 3]
    assert hits[0].score >= hits[1].score >= hits[2].score


def test_source_filter_only_returns_that_source(small_index, encoder):
    hits = small_index.query(encoder.encode_texts(["red bus"])[0], k=3, sources={"textcaps_val"})
    assert hits and all(h.item["source"] == "textcaps_val" for h in hits)


def test_k_larger_than_index_is_capped(small_index, encoder):
    hits = small_index.query(encoder.encode_texts(["dog"])[0], k=100)
    assert len(hits) == small_index.size == 6


def test_save_and_load_round_trip(tmp_path, small_index, encoder):
    small_index.save(tmp_path)
    loaded = SearchIndex.load(tmp_path, params=small_index.params)
    q = encoder.encode_texts(["a stop sign"])
    assert loaded.size == small_index.size and loaded.dim == small_index.dim
    assert loaded.items == small_index.items
    np.testing.assert_array_equal(loaded.search(q, 3)[1], small_index.search(q, 3)[1])


def test_load_rejects_mismatched_items(tmp_path, small_index):
    small_index.save(tmp_path)
    lines = (tmp_path / "items.jsonl").read_text().splitlines()
    (tmp_path / "items.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError):
        SearchIndex.load(tmp_path)


def test_build_rejects_length_mismatch(encoder, items):
    with pytest.raises(ValueError):
        SearchIndex.build(encoder.encode_texts(["a", "b"]), items)


def test_hnsw_matches_exact_search_on_random_data():
    rng = np.random.default_rng(0)
    gallery = rng.standard_normal((2000, 32)).astype(np.float32)
    gallery /= np.linalg.norm(gallery, axis=1, keepdims=True)
    queries = gallery[:100] + 0.05 * rng.standard_normal((100, 32)).astype(np.float32)
    index = SearchIndex.build(gallery, [{"id": i} for i in range(len(gallery))], m=16, ef_search=64)
    assert recall_at_k_vs_exact(index, gallery, queries, k=10) > 0.95
    # The nearest neighbour of a slightly perturbed photo is the photo itself.
    assert (exact_search(gallery, queries, 1)[:, 0] == np.arange(100)).mean() > 0.95
    lat = query_latency_ms(index, queries[:20])
    assert lat["queries"] == 20 and lat["p50"] >= 0
