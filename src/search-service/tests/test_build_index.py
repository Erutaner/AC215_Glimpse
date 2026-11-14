"""The batch job's data handling and measurements, with fake images and encoder."""

import json

import numpy as np
from PIL import Image

from search_service import build_index as bi
from search_service.model import resolve

from conftest import CAPTIONS


def _write_manifest(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(path)


def test_read_manifests_dedupes_and_limits(tmp_path):
    a = _write_manifest(tmp_path / "a.jsonl", [{"image_id": str(i), "image": f"gs://b/{i}.jpg", "captions": [f"c{i}"]}
                                               for i in range(5)])
    b = _write_manifest(tmp_path / "b.jsonl", [{"image_id": "0", "image": "gs://b/0.jpg", "captions": ["dup"]},
                                               {"image_id": "9", "image": "gs://b/9.jpg", "captions": ["c9"]}])
    photos, versions = bi.read_manifests({"a": a, "b": b}, tmp_path / "work", limit=3)
    assert [p["image"] for p in photos] == ["gs://b/0.jpg", "gs://b/1.jpg", "gs://b/2.jpg", "gs://b/9.jpg"]
    assert versions["a"]["images"] == 3 and versions["b"]["images"] == 1
    assert len(versions["a"]["sha256"]) == 64


def test_embed_photos_skips_unreadable_images(tmp_path, encoder, monkeypatch):
    photos = []
    for i, (_, cap) in enumerate(CAPTIONS):
        photos.append({"image": f"img{i}", "source": "s", "image_id": str(i), "captions": [cap]})
    photos.append({"image": "broken", "source": "s", "image_id": "x", "captions": ["nothing"]})

    def fake_loader(access):
        def load(path):
            if path == "broken":
                return None
            img = Image.new("RGB", (4, 4))
            img.info["caption"] = CAPTIONS[int(path[3:])][1]
            return img
        return load

    monkeypatch.setattr(bi, "make_loader", fake_loader)
    vectors, kept, stats = bi.embed_photos(encoder, photos, batch_size=4, workers=2, access="https")
    assert kept == list(range(len(CAPTIONS)))
    assert vectors.shape == (len(CAPTIONS), 64)
    assert stats["embedded"] == len(CAPTIONS) and stats["failed"] == 1 and stats["failed_examples"] == ["broken"]
    assert stats["images_per_second"] > 0


def test_retrieval_metrics_counts_ranks():
    gallery = np.eye(4, dtype=np.float32)
    queries = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0.9, 0, 0.1, 0]], dtype=np.float32)
    m = bi.retrieval_metrics(gallery, queries, np.array([0, 1, 2]))
    # Third query's true photo (2) ranks second behind photo 0.
    assert m["R@1"] == round(100 * 2 / 3, 2) and m["R@5"] == 100.0
    assert m["MRR"] == round((1 + 1 + 0.5) / 3, 4)
    # Without photo 0 in the gallery, the third query's photo is first.
    restricted = bi.retrieval_metrics(gallery, queries[1:], np.array([1, 2]),
                                      allowed=np.array([False, True, True, True]))
    assert restricted["R@1"] == 100.0 and restricted["gallery"] == 3


def test_evaluate_retrieval_scores_only_requested_sources(encoder):
    photos = [{"source": s, "captions": [c]} for s, c in CAPTIONS]
    vectors = encoder.encode_texts([c for _, c in CAPTIONS])
    out = bi.evaluate_retrieval(encoder, photos, vectors, ["textcaps_val"])
    assert set(out) == {"textcaps_val"}
    assert out["textcaps_val"]["whole_collection"]["R@1"] == 100.0
    assert out["textcaps_val"]["own_set_only"]["gallery"] == 3


def test_parse_args_validates_eval_sources():
    import pytest

    args = bi.parse_args(["--checkpoint", "m.pt", "--manifest", "a=x.jsonl", "--eval-sources", "a", "--out", "o"])
    assert args.specs == {"a": "x.jsonl"} and args.eval_list == ["a"]
    with pytest.raises(SystemExit):
        bi.parse_args(["--checkpoint", "m.pt", "--manifest", "a=x.jsonl", "--eval-sources", "b", "--out", "o"])


def test_model_names_match_glimpse_eval():
    assert resolve("siglip-vit-b16") == ("ViT-B-16-SigLIP", "webli")
    assert resolve("open_clip:ViT-B-32:laion2b_s34b_b79k") == ("ViT-B-32", "laion2b_s34b_b79k")
