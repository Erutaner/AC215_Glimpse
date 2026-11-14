"""Compare two local, trusted plain state-dict checkpoints without building a model.

Run from src/model-finetune with the existing environment:
python -m app.compare_checkpoints evaluated.pt served.pt --out equality.json

This checks tensor content, not model performance or historical provenance.
Supply recorded SHA-256 prefixes to bind the files to earlier run records.
No downloads, GPU work, or cloud writes are performed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch

from .storage import sha256_file

CHUNK = 1 << 18


def _load(path: Path) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected a nonempty plain tensor state dict")
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError("Expected string keys and tensor values, not a wrapped training checkpoint")
        if value.layout != torch.strided or value.is_quantized or value.is_complex():
            raise ValueError(f"Unsupported tensor layout or dtype for {key}")
    return state


def _tensor_record(tensor: torch.Tensor) -> dict:
    flat = tensor.detach().reshape(-1)
    digest = hashlib.sha256()
    finite = True
    for start in range(0, flat.numel(), CHUNK):
        chunk = flat[start:start + CHUNK].contiguous()
        digest.update(chunk.view(torch.uint8).numpy().tobytes())
        finite = finite and bool(torch.isfinite(chunk).all())
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": digest.hexdigest(), "finite": finite}


def compare(evaluated: Path, served: Path, expected_evaluated: str | None = None,
            expected_served: str | None = None) -> dict:
    inputs = {}
    for label, path, expected in (("evaluated", evaluated, expected_evaluated),
                                  ("served", served, expected_served)):
        if expected is not None and not re.fullmatch(r"[0-9a-fA-F]{16,64}", expected):
            raise ValueError("Expected hashes must be 16–64 hexadecimal characters")
        digest = sha256_file(path)
        inputs[label] = {"path": str(path), "file_sha256": digest,
                         "expected_sha256_prefix": expected,
                         "identity_matches": digest.startswith(expected.lower()) if expected else None}
    a, b = _load(evaluated), _load(served)
    missing, extra = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    details = []
    equal = not missing and not extra
    for key in sorted(set(a) & set(b)):
        left, right = _tensor_record(a[key]), _tensor_record(b[key])
        same = left == right and left["finite"] and right["finite"]
        row = {"key": key, "evaluated": left, "served": right, "exact_equal": same}
        if not same and left["shape"] == right["shape"] and left["dtype"] == right["dtype"]:
            x, y = a[key].reshape(-1), b[key].reshape(-1)
            count, max_abs = 0, 0.0
            for start in range(0, x.numel(), CHUNK):
                xc, yc = x[start:start + CHUNK], y[start:start + CHUNK]
                count += int((xc != yc).sum())
                if xc.is_floating_point() and left["finite"] and right["finite"]:
                    max_abs = max(max_abs, float((xc.double() - yc.double()).abs().max()))
            row["different_elements"] = count
            if x.is_floating_point() and left["finite"] and right["finite"]:
                row["max_abs_difference"] = max_abs
        equal = equal and same
        details.append(row)
    identity_ok = all(v["identity_matches"] is not False for v in inputs.values())
    return {"torch_version": torch.__version__, "inputs": inputs,
            "exact_tensor_equal": equal, "passed": equal and identity_ok,
            "both_identities_checked": all(v["identity_matches"] is True for v in inputs.values()),
            "missing_in_served": missing, "extra_in_served": extra,
            "compared_tensors": len(details), "tensors": details}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluated", type=Path)
    parser.add_argument("served", type=Path)
    parser.add_argument("--expected-evaluated-sha")
    parser.add_argument("--expected-served-sha")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    # Never overwrite either input checkpoint with a JSON report.
    if args.out.resolve() in {args.evaluated.resolve(), args.served.resolve()}:
        parser.error("--out must differ from both input checkpoints")
    report = compare(args.evaluated, args.served, args.expected_evaluated_sha, args.expected_served_sha)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "exact_tensor_equal", "both_identities_checked", "compared_tensors")}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
