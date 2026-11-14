"""The pipeline compiles and has the shape the README describes."""

import json
import pytest

import pipeline


@pytest.mark.parametrize("extra", [[], ["--production-run-dir", "gs://example/runs/prod"]])
def test_smoke_deploy_rejected_before_compile_or_submit(monkeypatch, tmp_path, capsys, extra):
    def forbidden_compile(*args, **kwargs):
        pytest.fail("unsafe smoke deployment reached compilation")

    monkeypatch.setattr(pipeline.compiler.Compiler, "compile", forbidden_compile)
    spec = tmp_path / "unsafe.json"
    with pytest.raises(SystemExit) as error:
        pipeline.main(["--spec", str(spec), "run", "--smoke", "--deploy", *extra])
    assert error.value.code == 2
    assert "--smoke cannot be combined with --deploy" in capsys.readouterr().err
    assert not spec.exists()


def test_pipeline_compiles_with_the_validation_gate(tmp_path):
    spec = tmp_path / "p.json"
    assert pipeline.main(["--spec", str(spec), "compile"]) == 0
    d = json.loads(spec.read_text())
    tasks = d["root"]["dag"]["tasks"]
    assert {"validate-data", "finetune", "evaluate", "decide", "condition-1"} <= set(tasks)
    # build-index only runs inside the "promoted" branch, i.e. when decide returns true
    assert "decide-Output" in tasks["condition-1"]["triggerPolicy"]["condition"]
    assert "build-index" in d["components"]["comp-condition-1"]["dag"]["tasks"]


def test_gpu_steps_run_on_spot_t4_with_the_training_image(tmp_path):
    spec = tmp_path / "p.json"
    pipeline.main(["--spec", str(spec), "compile"])
    d = json.loads(spec.read_text())
    params = d["components"]["comp-finetune"]["inputDefinitions"]["parameters"]
    pool = params["worker_pool_specs"]["defaultValue"][0]
    assert pool["machine_spec"]["accelerator_type"] == "NVIDIA_TESLA_T4"
    assert params["strategy"]["defaultValue"] == "SPOT"
    assert pool["container_spec"]["image_uri"] == pipeline.FINETUNE_IMAGE
    assert pool["container_spec"]["command"] == ["python", "-m", "app.train"]


def test_gpu_job_args_have_no_unresolved_placeholders(tmp_path):
    """The custom-job wrapper does not resolve ConcatPlaceholder; the job would get literal JSON."""
    spec = tmp_path / "p.json"
    pipeline.main(["--spec", str(spec), "compile"])
    d = json.loads(spec.read_text())
    for name in ("comp-finetune", "comp-evaluate", "comp-build-index"):
        pool = d["components"][name]["inputDefinitions"]["parameters"]["worker_pool_specs"]["defaultValue"][0]
        assert not any("Concat" in a for a in pool["container_spec"]["args"]), name


def _fake_gcs(monkeypatch, files: dict[str, dict]):
    """Serve gs:// JSON files from a dict through a stand-in google.cloud.storage."""
    import sys
    import types

    class Blob:
        def __init__(self, uri):
            self.uri = uri

        def download_as_text(self):
            return json.dumps(files[self.uri])

    class Bucket:
        def __init__(self, name):
            self.name = name

        def blob(self, key):
            return Blob(f"gs://{self.name}/{key}")

    class Client:
        def bucket(self, name):
            return Bucket(name)

    storage = types.ModuleType("google.cloud.storage")
    storage.Client = Client
    monkeypatch.setitem(sys.modules, "google.cloud.storage", storage)
    import google.cloud

    monkeypatch.setattr(google.cloud, "storage", storage, raising=False)


class _Metrics:
    def __init__(self):
        self.values = {}

    def log_metric(self, key, value):
        self.values[key] = value


def _report(r5):
    return {"t2i": {"R@5": {"value": r5 / 100}}}


RUNS = "gs://glimpse-512102-data/runs"


def _files(cand_dev, cand_coco, prod_dev=93.85, prod_coco=74.57):
    return {
        f"{RUNS}/new/summary.json": {"config": {"model": "siglip-vit-b16"}},
        f"{RUNS}/new/eval/new__textcaps_dev.json": _report(cand_dev),
        f"{RUNS}/new/eval/new__coco_karpathy5k_test.json": _report(cand_coco),
        f"{RUNS}/new/eval/siglip-vit-b16__textcaps_dev.json": _report(87.70),
        f"{RUNS}/new/eval/siglip-vit-b16__coco_karpathy5k_test.json": _report(72.43),
        f"{RUNS}/prod/eval/prod__textcaps_dev.json": _report(prod_dev),
        f"{RUNS}/prod/eval/prod__coco_karpathy5k_test.json": _report(prod_coco),
    }


def test_gate_promotes_a_better_model(monkeypatch):
    _fake_gcs(monkeypatch, _files(cand_dev=94.5, cand_coco=74.4))
    m = _Metrics()
    assert pipeline.decide.python_func(f"{RUNS}/new", f"{RUNS}/prod", 0.0, 0.5, m) is True
    assert round(m.values["textcaps_dev_gain"], 2) == 0.65


def test_gate_rejects_a_model_that_is_not_better(monkeypatch):
    _fake_gcs(monkeypatch, _files(cand_dev=93.0, cand_coco=75.0))
    assert pipeline.decide.python_func(f"{RUNS}/new", f"{RUNS}/prod", 0.0, 0.5, _Metrics()) is False


def test_gate_rejects_a_model_that_loses_coco(monkeypatch):
    _fake_gcs(monkeypatch, _files(cand_dev=95.0, cand_coco=73.0))
    assert pipeline.decide.python_func(f"{RUNS}/new", f"{RUNS}/prod", 0.0, 0.5, _Metrics()) is False


def test_gate_without_production_model_compares_with_pretrained(monkeypatch):
    _fake_gcs(monkeypatch, _files(cand_dev=90.0, cand_coco=72.5))
    m = _Metrics()
    assert pipeline.decide.python_func(f"{RUNS}/new", "", 0.0, 0.5, m) is True
    assert m.values["reference_textcaps_dev_R@5"] == 87.7

