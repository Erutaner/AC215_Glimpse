import json

import pytest

from app import submit
from app.config import TrainConfig, load_config


def test_defaults_are_valid():
    cfg = load_config([])
    assert cfg == TrainConfig()
    assert cfg.targets() == ("q", "v") and cfg.towers() == ("visual", "text") and cfg.gains() == (1.0,)
    assert set(cfg.manifests()) == {"textcaps_dev", "coco_karpathy5k_test"}
    assert cfg.train_manifest.endswith("/gcs/train.jsonl") and cfg.dev_manifest.endswith("/gcs/development.jsonl")
    assert cfg.run_dir().endswith("/runs/textcaps-lora")


def test_command_line_overrides_the_yaml_file(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("model: siglip-vit-b16\nlora_rank: 8\nlr: 2.0e-4\nwandb: true\nlora_alpha: 16\n")
    cfg = load_config(["--config", str(path), "--lora-rank", "4", "--no-amp", "--run-name", "r1"])
    assert (cfg.model, cfg.lora_rank, cfg.lr, cfg.wandb, cfg.amp, cfg.run_name) == \
        ("siglip-vit-b16", 4, 2e-4, True, False, "r1")
    assert isinstance(cfg.lora_alpha, float)


def test_unknown_yaml_options_are_rejected(tmp_path):
    path = tmp_path / "cfg.yaml"
    path.write_text("learning_rate: 1\n")
    with pytest.raises(ValueError, match="unknown options"):
        load_config(["--config", str(path)])


@pytest.mark.parametrize("flags", [["--lora-targets", "q,x"], ["--lora-towers", "audio"], ["--loss", "mse"],
                                   ["--run-name", "a/b"], ["--batch-size", "1"], ["--lora-targets", ""]])
def test_invalid_values_are_rejected(flags):
    with pytest.raises(ValueError):
        load_config(flags)


def test_eval_manifests_need_names():
    with pytest.raises(ValueError, match="name=path"):
        TrainConfig(eval_manifests="gs://b/x.jsonl").manifests()


def test_job_spec_spot_gpu_and_key_handling():
    spec = submit.job_spec("img:tag", "run-1", ["--wandb", "--epochs", "3"], wandb_key="secret-key", sha="abc")
    pool = spec["workerPoolSpecs"][0]
    assert spec["scheduling"]["strategy"] == "SPOT"
    assert pool["machineSpec"] == {"machineType": "n1-standard-8", "acceleratorType": "NVIDIA_TESLA_T4",
                                   "acceleratorCount": 1}
    assert pool["containerSpec"]["args"] == ["--run-name", "run-1", "--wandb", "--epochs", "3", "--require-gpu"]
    env = {e["name"]: e["value"] for e in pool["containerSpec"]["env"]}
    assert env == {"GLIMPSE_IMAGE": "img:tag", "GLIMPSE_GIT_SHA": "abc", "WANDB_API_KEY": "secret-key"}
    assert "secret-key" not in json.dumps(submit.redacted(spec))
    assert "secret-key" in json.dumps(spec)          # redaction works on a copy


def test_job_spec_on_demand_cpu_and_run_name_guard():
    spec = submit.job_spec("img", "r", [], accelerator="", spot=False, service_account="sa@x")
    assert spec["scheduling"]["strategy"] == "STANDARD" and spec["serviceAccount"] == "sa@x"
    assert spec["workerPoolSpecs"][0]["machineSpec"] == {"machineType": "n1-standard-8"}
    assert "--require-gpu" not in spec["workerPoolSpecs"][0]["containerSpec"]["args"]
    with pytest.raises(ValueError):
        submit.job_spec("img", "r", ["--run-name", "other"])


def test_dry_run_prints_a_redacted_spec(tmp_path, capsys):
    key = tmp_path / "key.txt"
    key.write_text("secret-key\n")
    code = submit.main(["--image", "img", "--run-name", "r", "--wandb-key-file", str(key), "--dry-run",
                        "--", "--wandb"])
    out = capsys.readouterr().out
    assert code == 0 and '"***"' in out and "secret-key" not in out


def test_job_spec_for_an_evaluation_only_job():
    spec = submit.job_spec("img", "eval-val", ["--run-dir", "gs://b/runs/r", "--wandb"], module="app.evaluate")
    container = spec["workerPoolSpecs"][0]["containerSpec"]
    assert container["command"] == ["python", "-m", "app.evaluate"]
    assert container["args"] == ["--run-dir", "gs://b/runs/r", "--wandb"]     # no run name, no trainer flags
