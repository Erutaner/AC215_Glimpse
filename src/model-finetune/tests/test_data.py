import json
import random
import tarfile

import pytest
from PIL import Image

from app import data, pack


def _records(n=50):
    return [{"image_id": f"id{i}", "image": f"gs://b/x/img{i}.jpg", "captions": [f"c{i}a", f"c{i}b", f"c{i}c"]}
            for i in range(n)]


def test_load_records_reads_the_manifest(caption_library):
    records = data.load_records(caption_library["manifest"])
    assert len(records) == 40 and records[0]["image_id"] == "id000" and len(records[0]["captions"]) == 3
    assert len(data.load_records(caption_library["manifest"], limit=7)) == 7
    assert data.image_name(records[3]) == "img003.jpg"


def test_load_records_rejects_bad_manifests(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text(json.dumps({"image_id": "a", "image": "a.jpg", "captions": ["  "]}) + "\n")
    with pytest.raises(ValueError, match="no captions"):
        data.load_records(str(empty))
    dup = tmp_path / "dup.jsonl"
    row = json.dumps({"image_id": "a", "image": "a.jpg", "captions": ["x"]})
    dup.write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        data.load_records(str(dup))


def test_dev_split_is_deterministic_disjoint_and_order_independent():
    records = _records()
    train, dev = data.split_dev(records, 10, seed=215)
    assert len(dev) == 10 and len(train) == 40
    assert not {r["image_id"] for r in train} & {r["image_id"] for r in dev}

    shuffled = records[:]
    random.Random(1).shuffle(shuffled)
    _, dev_again = data.split_dev(shuffled, 10, seed=215)
    assert {r["image_id"] for r in dev} == {r["image_id"] for r in dev_again}

    _, other_seed = data.split_dev(records, 10, seed=1)
    assert {r["image_id"] for r in dev} != {r["image_id"] for r in other_seed}
    assert data.split_dev(records, 0, seed=215) == (records, [])
    with pytest.raises(ValueError):
        data.split_dev(records, 50, seed=215)


def test_caption_choice_is_deterministic_and_varies_by_epoch():
    picks = [data.caption_index(215, epoch, "id7", 5) for epoch in range(40)]
    assert picks == [data.caption_index(215, epoch, "id7", 5) for epoch in range(40)]
    assert set(picks) == {0, 1, 2, 3, 4}


def test_epoch_batches_shuffle_drop_the_tail_and_resume():
    batches = data.epoch_batches(50, 8, seed=215, epoch=0)
    flat = [i for b in batches for i in b]
    assert len(batches) == 6 and all(len(b) == 8 for b in batches)
    assert len(set(flat)) == 48 and set(flat) <= set(range(50))
    assert batches == data.epoch_batches(50, 8, seed=215, epoch=0)
    assert batches != data.epoch_batches(50, 8, seed=215, epoch=1)
    assert data.epoch_batches(50, 8, seed=215, epoch=0, start_batch=4) == batches[4:]


def test_pack_roundtrip(caption_library, tmp_path):
    big = Image.new("RGB", (1200, 800), "white")
    big.save(f"{caption_library['images']}/img000.jpg")
    out = tmp_path / "packs" / "train_64.tar"
    meta = pack.build(caption_library["manifest"], caption_library["images"], str(out),
                      short_side=64, workers=2)
    assert meta["images"] == 40 and meta["sha256"] and out.with_name(out.name + ".json").exists()
    with tarfile.open(out) as tar:
        assert len(tar.getnames()) == 40

    folder = data.fetch_pack(str(out), tmp_path / "cache")
    assert (folder / ".complete").read_text() == meta["sha256"]
    with Image.open(folder / "img000.jpg") as img:
        assert min(img.size) == 64 and img.size == (96, 64)     # resized, aspect kept
    with Image.open(folder / "img001.jpg") as img:
        assert img.size == (32, 24)                              # small images are not enlarged
    assert data.fetch_pack(str(out), tmp_path / "cache") == folder

    records = data.load_records(caption_library["manifest"])
    data.check_images(records, folder)
    with pytest.raises(FileNotFoundError):
        data.check_images(records + [{"image_id": "x", "image": "missing.jpg", "captions": ["c"]}], folder)


def test_datasets_return_images_and_the_epoch_caption(caption_library):
    from conftest import IMAGE, tiny_transform

    records = data.load_records(caption_library["manifest"])
    ds = data.CaptionImages(records, caption_library["images"], tiny_transform, seed=215, epoch=2)
    image, caption = ds[5]
    assert tuple(image.shape) == (3, IMAGE, IMAGE)
    assert caption == records[5]["captions"][data.caption_index(215, 2, "id005", 3)]
    assert len(data.Images(records, caption_library["images"], tiny_transform)) == 40
    captions, owner = data.flatten_captions(records[:2])
    assert len(captions) == 6 and owner == [0, 0, 0, 1, 1, 1]


def test_seeded_crop_is_deterministic_and_normalised():
    import random

    import torch

    crop = data.SeededCrop(16, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), scale=(0.5, 1.0))
    image = Image.effect_noise((80, 60), 60).convert("RGB")
    a = crop(image, random.Random(1))
    assert tuple(a.shape) == (3, 16, 16) and a.min() >= -1.001 and a.max() <= 1.001
    assert torch.equal(a, crop(image, random.Random(1)))
    assert not torch.equal(a, crop(image, random.Random(2)))
    for seed in range(50):
        left, top, right, bottom = crop.box(80, 60, random.Random(seed))
        assert 0 <= left < right <= 80 and 0 <= top < bottom <= 60
        assert (right - left) * (bottom - top) >= 0.45 * 80 * 60


def test_crops_depend_on_seed_epoch_and_image_only(caption_library):
    import torch

    records = data.load_records(caption_library["manifest"])
    crop = data.SeededCrop(16, mean=(0, 0, 0), std=(1, 1, 1), scale=(0.3, 0.6))
    first = data.CaptionImages(records, caption_library["images"], crop, seed=215, epoch=0)
    again = data.CaptionImages(records, caption_library["images"], crop, seed=215, epoch=0)
    later = data.CaptionImages(records, caption_library["images"], crop, seed=215, epoch=1)
    assert torch.equal(first[3][0], again[3][0])
    assert not torch.equal(first[3][0], later[3][0])


def test_thread_loader_matches_sequential_loading(caption_library):
    import torch
    from conftest import tiny_transform

    records = data.load_records(caption_library["manifest"])
    ds = data.CaptionImages(records, caption_library["images"], tiny_transform, seed=215, epoch=0)
    batches = data.epoch_batches(len(ds), 8, seed=215, epoch=0)
    plain = list(data.ThreadLoader(ds, batches, workers=0))
    threaded = list(data.ThreadLoader(ds, batches, workers=3, prefetch=2))
    assert len(plain) == len(threaded) == len(batches)
    for (img_a, cap_a), (img_b, cap_b) in zip(plain, threaded):
        assert torch.equal(img_a, img_b) and cap_a == cap_b
    assert cap_a == [ds.caption(i) for i in batches[-1]]

    images = list(data.ThreadLoader(data.Images(records, caption_library["images"], tiny_transform),
                                    data.sequential_batches(40, 16), workers=2))
    assert [len(x) for x in images] == [16, 16, 8]


def test_weights_cache_roundtrip(tmp_path, monkeypatch):
    from app import weights

    home = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(home))
    cache = str(tmp_path / "bucket")
    assert weights.restore("model-a", cache) is False and weights.snapshot() == set()

    before = weights.snapshot()
    repo = home / "hub" / "models--org--model-a"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "abc").write_text("weights")
    (repo / "snapshots" / "rev").mkdir(parents=True)
    (repo / "snapshots" / "rev" / "model.bin").write_text("weights")
    assert weights.save("model-a", cache, before) is True
    assert weights.save("model-a", cache, before) is False        # already saved
    assert weights.save("model-b", cache, weights.snapshot()) is False   # nothing new to save

    other = tmp_path / "hf2"
    monkeypatch.setenv("HF_HOME", str(other))
    assert weights.restore("model-a", cache) is True
    assert (other / "hub" / "models--org--model-a" / "snapshots" / "rev" / "model.bin").read_text() == "weights"
    assert weights.restore("model-a", "") is False
