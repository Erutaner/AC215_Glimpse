import json

from conftest import ColorOracle

from glimpse_eval import cli


def test_evaluate_compare_and_cache(color_manifest, tmp_path, capsys):
    out, cache = tmp_path / "results", tmp_path / "cache"
    common = ["--manifest", str(color_manifest), "--out-dir", str(out), "--cache-dir", str(cache),
              "--n-boot", "500"]

    assert cli.main(["evaluate", "--model", "color-oracle", *common]) == 0
    oracle = json.loads((out / "color-oracle__color.json").read_text())
    assert oracle["n_images"] == 12 and oracle["n_captions"] == 60
    assert oracle["t2i"]["R@1"]["value"] == 1.0
    assert oracle["i2t"]["R@1"]["value"] == 1.0
    assert set(oracle["slices"]) == {"mentions_text=False", "mentions_text=True"}
    assert oracle["slices"]["mentions_text=True"]["n"] == 12
    assert not oracle["cache"]["image_hit"]

    calls = dict(ColorOracle.calls)
    assert cli.main(["evaluate", "--model", "color-oracle", *common]) == 0
    again = json.loads((out / "color-oracle__color.json").read_text())
    assert again["cache"] == {"image_hit": True, "text_hit": True}
    assert ColorOracle.calls == calls  # nothing re-encoded

    assert cli.main(["evaluate", "--model", "color-random", *common]) == 0
    rand = json.loads((out / "color-random__color.json").read_text())
    assert rand["t2i"]["R@1"]["value"] < 0.5

    report_path = tmp_path / "cmp.json"
    assert cli.main(["compare", str(out / "color-oracle__color.json"), str(out / "color-random__color.json"),
                     "--n-boot", "2000", "--out", str(report_path)]) == 0
    rep = json.loads(report_path.read_text())
    main = [t for t in rep["tests"] if t["scope"] == "all" and t["direction"] == "t2i" and t["metric"] == "R@5"][0]
    assert main["diff"] > 0 and main["significant"]
    assert any(t["scope"] == "mentions_text=True" for t in rep["tests"])
    text = capsys.readouterr().out
    assert "color-oracle  vs  color-random" in text


def test_compare_refuses_different_data_versions(color_manifest, tmp_path):
    out = tmp_path / "r"
    cli.main(["evaluate", "--model", "color-oracle", "--manifest", str(color_manifest),
              "--out-dir", str(out), "--no-cache", "--n-boot", "100"])
    other = color_manifest.with_name("other.jsonl")
    other.write_text(color_manifest.read_text().replace("a plain", "one plain"))
    cli.main(["evaluate", "--model", "color-random", "--manifest", str(other),
              "--out-dir", str(out), "--no-cache", "--n-boot", "100"])
    try:
        cli.main(["compare", str(out / "color-oracle__color.json"), str(out / "color-random__other.json")])
    except SystemExit as e:
        assert "different data versions" in str(e)
    else:
        raise AssertionError("expected a refusal")


def test_leakage_command_fails_ci_on_overlap(color_manifest, tmp_path):
    assert cli.main(["leakage", "--train", str(color_manifest), "--eval", str(color_manifest),
                     "--fail-on-leak", "--out", str(tmp_path / "leak.json")]) == 1
    rep = json.loads((tmp_path / "leak.json").read_text())
    assert len(rep[str(color_manifest)]["exact"]) == 12
