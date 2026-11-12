import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from glimpse_eval import leakage, prepare
from glimpse_eval.cache import EmbeddingCache
from glimpse_eval.manifest import fingerprint, load_manifest


def _photo(path, seed):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, size=(12, 12, 3), dtype=np.uint8)
    Image.fromarray(base).resize((96, 96), Image.BILINEAR).save(path, quality=95)


def test_leakage_finds_exact_and_near_duplicates(tmp_path):
    for i in range(4):
        _photo(tmp_path / f"train{i}.jpg", i)
    (tmp_path / "eval_exact.jpg").write_bytes((tmp_path / "train0.jpg").read_bytes())
    Image.open(tmp_path / "train1.jpg").resize((80, 80)).filter(ImageFilter.GaussianBlur(0.5)) \
        .save(tmp_path / "eval_near.jpg", quality=70)
    _photo(tmp_path / "eval_clean.jpg", 99)
    train = [str(tmp_path / f"train{i}.jpg") for i in range(4)]
    ev = [str(tmp_path / n) for n in ("eval_exact.jpg", "eval_near.jpg", "eval_clean.jpg")]
    rep = leakage.find_leaks(train, ev, max_distance=6)
    assert [e["eval"] for e in rep["exact"]] == [ev[0]]
    assert [n["eval"] for n in rep["near"]] == [ev[1]]
    assert ev[2] not in rep["leaked_eval_images"]


def test_hamming_matches_python_bitcount():
    a = np.array([0, 0xFFFF, 0x0F0F0F0F0F0F0F0F], dtype=np.uint64)
    b = np.array([0, 1, 0xFFFFFFFFFFFFFFFF], dtype=np.uint64)
    d = leakage.hamming(a, b)
    for i in range(3):
        for j in range(3):
            assert d[i, j] == bin(int(a[i]) ^ int(b[j])).count("1")


def test_textcaps_converter_groups_captions_and_flags_text(tmp_path):
    data = {"data": [
        {"image_id": "img1", "image_name": "img1", "caption_str": "A sign that reads EXIT",
         "reference_strs": ["A sign that reads EXIT", "a red exit sign", "a door", "a hallway", "an exit"]},
        {"image_id": "img2", "image_name": "img2", "caption_str": "a dog on grass",
         "reference_strs": ["a dog on grass", "a brown dog"]},
    ]}
    ocr = {"data": [{"image_id": "img1", "ocr_tokens": ["EXIT"]}, {"image_id": "img2", "ocr_tokens": []}]}
    (tmp_path / "tc.json").write_text(json.dumps(data))
    (tmp_path / "ocr.json").write_text(json.dumps(ocr))
    out = prepare.textcaps(tmp_path / "tc.json", "imgs", tmp_path / "tc.jsonl", ocr_json=tmp_path / "ocr.json")
    ds = load_manifest(out)
    assert ds.n_images == 2 and ds.n_captions == 7
    assert Path(ds.image_paths[0]).parts[-2:] == ("imgs", "img1.jpg")
    flags = [m["mentions_text"] for m in ds.caption_meta]
    assert flags[:5] == [True, True, False, False, True]  # "exit" matches the OCR token
    assert ds.caption_meta[0]["slice_source"] == "ocr"
    assert ds.caption_meta[5]["slice_source"] == "heuristic"  # no OCR tokens for img2


def test_coco_converter_keeps_five_captions(tmp_path):
    coco = {"images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
            "annotations": [{"id": k, "image_id": 1, "caption": f"cap {k}"} for k in range(7)]
            + [{"id": 10, "image_id": 2, "caption": "a STOP sign"}]}
    (tmp_path / "c.json").write_text(json.dumps(coco))
    ds = load_manifest(prepare.coco(tmp_path / "c.json", "val2017", tmp_path / "c.jsonl"))
    assert ds.caption_image.tolist() == [0, 0, 0, 0, 0, 1]
    assert ds.caption_meta[-1]["mentions_text"] is True


def test_heuristic_text_detection():
    assert prepare.mentions_text('a shirt that says "hello"')[0]
    assert prepare.mentions_text("a bus with the number 42")[0]
    assert not prepare.mentions_text("a cat sleeping on a couch")[0]


def test_fingerprint_prefers_dvc_md5(tmp_path):
    f = tmp_path / "set.jsonl"
    f.write_text('{"image": "x.jpg", "captions": ["c"]}\n')
    assert fingerprint(f).startswith("sha256:")
    (tmp_path / "set.jsonl.dvc").write_text("outs:\n- md5: 0123456789abcdef0123456789abcdef\n  path: set.jsonl\n")
    assert fingerprint(f) == "dvc:0123456789abcdef0123456789abcdef"


def test_cache_roundtrip_and_key_isolation(tmp_path):
    cache = EmbeddingCache(str(tmp_path / "c"))
    k1 = cache.key("enc-a", "data-1", "image")
    k2 = cache.key("enc-a", "data-2", "image")
    assert k1 != k2
    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    got, hit = cache.get_or_compute(k1, lambda: arr)
    assert not hit and np.array_equal(got, arr)
    got, hit = cache.get_or_compute(k1, lambda: 1 / 0)
    assert hit and np.array_equal(got, arr)
    assert cache.get(k2) is None
