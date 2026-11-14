import json

import pytest
import torch

from app.compare_checkpoints import compare, main
from app.storage import sha256_file


def pair(tmp_path, a, b):
    left, right = tmp_path / "evaluated.pt", tmp_path / "served.pt"
    torch.save(a, left)
    torch.save(b, right)
    return left, right


def test_equal_tensors_despite_serialization_and_order(tmp_path):
    state = {"weight": torch.arange(6).reshape(2, 3).float(), "scalar": torch.tensor(1.0),
             "bfloat": torch.ones(2, dtype=torch.bfloat16), "empty": torch.empty(0)}
    a, b = pair(tmp_path, state, dict(reversed(list(state.items()))))
    assert sha256_file(a) != sha256_file(b)
    report = compare(a, b, sha256_file(a)[:16], sha256_file(b))
    assert report["passed"] and report["both_identities_checked"]
    assert report["compared_tensors"] == 4


@pytest.mark.parametrize("change", ["value", "shape", "dtype", "key", "nan", "inf"])
def test_differences_fail(tmp_path, change):
    a = {"weight": torch.tensor([1.0, 2.0])}
    b = {"weight": a["weight"].clone()}
    if change == "value": b["weight"][1] += 0.25
    elif change == "shape": b["weight"] = b["weight"].reshape(1, 2)
    elif change == "dtype": b["weight"] = b["weight"].double()
    elif change == "key": b = {"other": b["weight"]}
    else: a["weight"][0] = b["weight"][0] = float(change)
    report = compare(*pair(tmp_path, a, b))
    assert not report["passed"]
    if change == "value":
        assert report["tensors"][0]["different_elements"] == 1
        assert report["tensors"][0]["max_abs_difference"] == 0.25


def test_wrong_recorded_identity_fails_even_with_equal_weights(tmp_path):
    a, b = pair(tmp_path, {"w": torch.ones(2)}, {"w": torch.ones(2)})
    report = compare(a, b, "0" * 64)
    assert report["exact_tensor_equal"] and not report["passed"]


def test_cli_writes_json_and_returns_failure(tmp_path):
    a, b = pair(tmp_path, {"w": torch.ones(2)}, {"w": torch.zeros(2)})
    out = tmp_path / "report.json"
    assert main([str(a), str(b), "--out", str(out)]) == 1
    assert json.loads(out.read_text())["passed"] is False


def test_cli_cannot_overwrite_inputs(tmp_path):
    a, b = pair(tmp_path, {"w": torch.ones(2)}, {"w": torch.ones(2)})
    old = a.read_bytes()
    with pytest.raises(SystemExit):
        main([str(a), str(b), "--out", str(a)])
    assert a.read_bytes() == old


def test_wrapped_training_checkpoint_rejected(tmp_path):
    a, b = pair(tmp_path, {"adapter": {"w": torch.ones(2)}}, {"w": torch.ones(2)})
    with pytest.raises(ValueError, match="plain|wrapped"):
        compare(a, b)
