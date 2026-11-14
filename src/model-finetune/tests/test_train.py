"""End-to-end runs of the training loop with a tiny model on CPU."""

import json
import math

import pytest
import torch

pytest.importorskip("glimpse_eval")

from app import lora, losses, train                      # noqa: E402
from app.config import TrainConfig                       # noqa: E402
from conftest import tiny_builder                        # noqa: E402


def _config(library, run_name, **overrides) -> TrainConfig:
    values = dict(model="tiny", lora_rank=4, lora_alpha=8, train_manifest=library["manifest"],
                  dev_manifest="", weights_cache="", image_root=library["images"], dev_images=8, epochs=2, batch_size=8, lr=5e-3,
                  num_workers=0, run_name=run_name, output_dir=str(library["root"] / "runs"),
                  cache_dir=str(library["root"] / "cache"), ckpt_every=1, log_every=2, amp=False)
    values.update(overrides)
    cfg = TrainConfig(**values)
    cfg.validate()
    return cfg


def test_lr_schedule_warms_up_then_decays():
    lrs = [train.lr_at(s, 100, 1.0, 10) for s in range(100)]
    assert lrs[0] == pytest.approx(0.1) and lrs[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(lrs[9:], lrs[10:]))
    assert lrs[-1] < 0.01


def test_a_run_writes_weights_that_load_into_a_plain_model(caption_library):
    cfg = _config(caption_library, "run-a")
    summary = train.run(cfg, builder=tiny_builder)
    run_dir = caption_library["root"] / "runs" / "run-a"
    for name in ("adapter.pt", "merged.pt", "summary.json", "ckpt/last.pt", "ckpt/best.pt"):
        assert (run_dir / name).exists(), name

    # 40 images, 8 held out, batches of 8: four steps per epoch.
    assert summary["train_images"] == 32 and summary["dev_images_used"] == 8
    assert summary["total_steps"] == 8 and [h["step"] for h in summary["history"]] == [4, 8]
    assert set(summary["baseline_dev"]) >= {"t2i/R@1", "t2i/R@5", "i2t/R@5", "t2i/MRR"}
    assert summary["best"]["epoch"] in (1, 2) and summary["restarts"] == 0
    assert all(math.isfinite(h["train_loss"]) and h["train_loss"] > 0 for h in summary["history"])
    saved = json.loads((run_dir / "summary.json").read_text())
    assert saved["merged_sha256"] == summary["merged_sha256"] and saved["config"]["lora_rank"] == 4

    plain = tiny_builder("tiny")[0]
    merged = torch.load(run_dir / "merged.pt", weights_only=True)
    plain.load_state_dict(merged, strict=True)
    base = tiny_builder("tiny")[0].state_dict()
    changed = [k for k in base if not torch.equal(base[k], merged[k])]
    assert changed and all(k.endswith("in_proj_weight") for k in changed)

    adapter = torch.load(run_dir / "adapter.pt", weights_only=True)
    assert adapter["meta"]["rank"] == 4 and adapter["meta"]["targets"] == ["q", "v"]


@pytest.mark.parametrize("model_name", ["tiny", "tiny-timm"])
def test_evaluator_rebuild_matches_trainer_export(caption_library, model_name):
    """Exercise the real export/rebuild paths on both supported attention layouts."""
    from app.compare_checkpoints import compare
    from app.evaluate import build_checkpoints

    cfg = _config(caption_library, "roundtrip", model=model_name, epochs=1)
    summary = train.run(cfg, builder=tiny_builder)
    work = caption_library["root"] / "evaluation-rebuild"
    work.mkdir()
    name, rebuilt = build_checkpoints(cfg.run_dir(), (1.0,), work, tiny_builder)
    assert name == model_name
    report = compare(rebuilt[1.0], caption_library["root"] / "runs" / "roundtrip" / "merged.pt",
                     expected_served=summary["merged_sha256"])
    assert report["passed"]
    assert report["exact_tensor_equal"]

def test_an_interrupted_run_resumes_to_the_same_result(caption_library, monkeypatch):
    reference = train.run(_config(caption_library, "run-ref"), builder=tiny_builder)

    calls = {"n": 0}
    real = losses.clip_loss

    def failing(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 6:                       # dies in the second epoch, after the checkpoint of step 5
            raise KeyboardInterrupt("simulated preemption")
        return real(*args, **kwargs)

    cfg = _config(caption_library, "run-cut")
    monkeypatch.setattr(losses, "clip_loss", failing)
    with pytest.raises(KeyboardInterrupt):
        train.run(cfg, builder=tiny_builder)
    monkeypatch.setattr(losses, "clip_loss", real)
    resumed = train.run(cfg, builder=tiny_builder)

    assert resumed["restarts"] == 1
    assert [h["step"] for h in resumed["history"]] == [4, 8]
    runs = caption_library["root"] / "runs"
    a = torch.load(runs / "run-ref" / "merged.pt", weights_only=True)
    b = torch.load(runs / "run-cut" / "merged.pt", weights_only=True)
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    assert resumed["best"]["t2i/R@5"] == pytest.approx(reference["best"]["t2i/R@5"])


def test_a_run_name_cannot_be_reused_with_other_settings(caption_library):
    train.run(_config(caption_library, "run-b", epochs=1), builder=tiny_builder)
    with pytest.raises(ValueError, match="different settings"):
        train.run(_config(caption_library, "run-b", epochs=1, lora_rank=2), builder=tiny_builder)


def test_sigmoid_loss_models_train_and_merge(caption_library):
    cfg = _config(caption_library, "run-timm", model="tiny-timm", epochs=1, lora_targets="q,v,out,mlp")
    summary = train.run(cfg, builder=tiny_builder)
    assert summary["loss_name"] == "siglip" and summary["adapted_weights"] > 4
    model = tiny_builder("tiny-timm")[0]
    merged = torch.load(caption_library["root"] / "runs" / "run-timm" / "merged.pt", weights_only=True)
    model.load_state_dict(merged, strict=True)
    assert not lora.lora_parameters(model)


def test_require_gpu_stops_a_run_without_one(caption_library):
    if torch.cuda.is_available():
        pytest.skip("a GPU is present")
    with pytest.raises(RuntimeError, match="sees no GPU"):
        train.run(_config(caption_library, "run-gpu", require_gpu=True), builder=tiny_builder)


def _write_split(library, name, lines):
    path = library["root"] / name
    path.write_text("\n".join(lines) + "\n")
    return str(path)


def test_a_separate_development_manifest_replaces_the_holdout(caption_library):
    lines = open(caption_library["manifest"]).read().splitlines()
    train_path = _write_split(caption_library, "split_train.jsonl", lines[:30])
    dev_path = _write_split(caption_library, "split_dev.jsonl", lines[30:])
    cfg = _config(caption_library, "run-split", train_manifest=train_path, dev_manifest=dev_path, epochs=1)
    summary = train.run(cfg, builder=tiny_builder)
    assert summary["train_images"] == 30 and summary["dev_images_used"] == 10
    assert summary["total_steps"] == 3                    # all 30 training images are used: 3 batches of 8
    assert summary["dev_manifest_sha256"] and summary["dev_manifest_sha256"] != summary["train_manifest_sha256"]
    assert summary["best"]["epoch"] == 1


def test_overlapping_training_and_development_manifests_are_rejected(caption_library):
    lines = open(caption_library["manifest"]).read().splitlines()
    train_path = _write_split(caption_library, "leaky_train.jsonl", lines[:30])
    dev_path = _write_split(caption_library, "leaky_dev.jsonl", lines[25:])
    cfg = _config(caption_library, "run-leaky", train_manifest=train_path, dev_manifest=dev_path, epochs=1)
    with pytest.raises(ValueError, match="both the training and the development"):
        train.run(cfg, builder=tiny_builder)

