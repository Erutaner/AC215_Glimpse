# MS3 focused fixes and verification — 2026-11-14

Reviewed parent: `9ee705069b3d691779c78c6a2c1b5bd9d2f3a022` on `milestone3`.

## Deployment safety

The CLI previously accepted `run --smoke --deploy`. Smoke mode compares against
the pretrained baseline rather than production, so a successful smoke promotion
could deploy a weaker model. The CLI now rejects this combination before pipeline
compilation or submission, including when `--production-run-dir` is supplied.
The historical smoke did not deploy; this fixes a possible future operation.
The documented deployment example now uses a full candidate run.

## Executed tests

From each component directory, ran `python -m pytest -q`:

| Component | Result | Coverage relevant to this review |
|---|---|---|
| `src/ml-workflow` | 9 passed | Actual KFP compilation, task wiring, promotion decisions, and two new smoke/deploy rejection cases |
| `src/search-service` | 28 passed | API and index behavior using the suite's synthetic encoder/fixtures |

These 37 tests ran in an isolated Python 3.12 environment using dependencies
within the component's declared ranges, not an exact recreation of the committed
container/lock environment. Installed versions included KFP 2.18.0,
google-cloud-pipeline-components 2.23.0, google-cloud-aiplatform 1.165.1,
google-cloud-storage 3.17.1 and pytest 9.2.0. Three KFP JSON compilation warnings
and one Starlette/httpx deprecation warning were non-fatal. No model weights were
downloaded for these tests; they do not establish numerical model parity.

## Live deployed response

POST `https://glimpse-search-r4gwujqzea-uc.a.run.app/v1/search` with
`{"query":"a book about CEOs sitting on a box","k":3}` returned HTTP 200,
three ranked results, model `siglip-vit-b16`, index `ms3-siglip-b16-r64-30k`,
and `photos_searched: 30119`.

- [Raw POST response](../../../../docs/screenshots/ms3/search-api-live-20261114.json)
- [Browser GET response screenshot](../../../../docs/screenshots/ms3/search-api-live-20261114.png)

The browser GET used the same query and k and returned the same ranks. It is a
separate request, so its reported timing differs from the POST response.
The POST reported 425.64 ms server processing; the screenshot reports 178.95 ms.
Neither is end-to-end latency or a controlled performance benchmark.

## Remaining verification limits

- Cloud Logging for team project `glimpse-512102` denied the reviewing account
  permission. No authenticated request log or deployed revision/image digest was
  retrieved. A teammate with project log/revision access should add that evidence.
- **Resolved:** the evaluated-versus-served checkpoint comparison passed for all
  314 tensors, and reconstruction matched the recorded evaluation fingerprint.
  See the production verification and machine-readable evidence below.
- These checks do not rerun training, fine-tuned evaluation, or the full cloud
  pipeline. No model was redeployed and no infrastructure was provisioned.

The root status now points to completed fine-tuning/selection and labels older
handoffs historical. The selected-model validation table no longer claims that
official validation was accessed only once across the project's history.

## Follow-up: training and checkpoint-comparison tests

The complete fine-tuning suite now passes on CPU: **64 tests**, comprising the
51 existing tests plus 13 new comparison/export-rebuild cases. This includes
small synthetic training runs, interrupted-run resume, and adapter merging.
Two new end-to-end tests rebuild the trainer's exported adapter through the real
`evaluate.build_checkpoints` path and verify exact equality with its `merged.pt`
export, for both CLIP-style and timm/SigLIP-style attention layouts. This is
code-path validation with tiny models, not a rerun of the production model.

Executed from `src/model-finetune`, using isolated Python 3.12 and PyTorch
2.5.1+cpu (the repository pins 2.5.1; no CUDA/device parity is claimed):

```bash
PYTHONPATH=../glimpse-eval/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
```

`app.compare_checkpoints` now provides a local-file-only comparison utility.
It memory-maps plain state dicts on CPU, checks keys, shapes, dtypes, finite
values and tensor bytes, and reports differing elements and maximum absolute
floating-point differences. It hashes tensor data in chunks; a non-contiguous
tensor can require a contiguous copy of that tensor. It rejects non-tensor
training payloads and prevents overwriting either input with its report.
Expected file hashes bind the supplied inputs to earlier records; it never
downloads weights or changes a deployment.

For the selected run, if both exact files are available locally, run this with
the existing fine-tuning environment from `src/model-finetune` (replace paths):

```bash
python -m app.compare_checkpoints /path/to/merged-g1.00.pt /path/to/merged.pt \
  --expected-evaluated-sha 85f26a12887649ab \
  --expected-served-sha 2e5129c02e642fc92af7868624b5a140d7d5cac7054a33a74f5e5d0c76fcd7d9 \
  --out checkpoint-equality.json
```

Exit status 0 requires identical finite tensor contents and matching supplied
file-hash expectations. Exit 1 reports a mismatch. If an evaluated checkpoint
is reconstructed, its recorded hash prefix must also match before identifying
it as the historical evaluation artifact; a failed hash check is not by itself
proof of different tensors. Do not omit the identity checks to claim historical
equivalence.

Read-only GCS object listing confirmed the selected run stores `merged.pt`
(812,716,160 bytes) and `adapter.pt` (18,907,958 bytes), but not the evaluator's
temporary `merged-g1.00.pt`. Cached base weights are present at
`cache/weights/siglip-vit-b16.tar` (815,155,200 bytes). Total download for a
reconstruction attempt: 1,646,779,318 bytes (about 1.53 GiB), with estimated
3–5 GiB peak host RAM. The download was initially blocked pending advance
disclosure; the user then approved it, and the production comparison below ran.

The Cloud Run console was also checked with the reviewing account: project
`glimpse-512102` returned "Permission denied (or the resource may not exist)."
Thus local `gcloud` installation is not a prerequisite for the tests above and
would not itself grant the missing project permissions. The successful live
API response remains separate evidence that the service processes requests.

## Production checkpoint verification — passed

Completed 2026-11-14 at 20:18 UTC in the review workspace, not the user's laptop.
The downloaded production checkpoint and adapter matched the original training
summary's full SHA-256 values. The cached base weights contain Hugging Face
revision `41f575766f40e752fdd1383e9565b7f02388c1c4` of `timm/ViT-B-16-SigLIP`.
Reconstruction ran offline through `evaluate.build_checkpoints` and the real
`train.build_model`, using the verified adapter at gain 1.0.

| Check | Result |
|---|---|
| Reconstructed evaluation file SHA-256 | `85f26a12887649ab2ead2c7e41701ab65a0bc3dac0188a2932ebafc980eb7ce2` |
| Historical evaluation fingerprint | Matches recorded prefix `85f26a12887649ab` |
| Served checkpoint file SHA-256 | `2e5129c02e642fc92af7868624b5a140d7d5cac7054a33a74f5e5d0c76fcd7d9` |
| Tensor keys, shapes, dtypes, finite values, and byte content | All 314 tensors identical; no missing or extra keys |
| Serialized archive contents, after removing root directory names | All 318 entries have identical contents |
| Archive root directory names | `merged-g1.00/` versus `merged/` |
| Measured peak host memory | 2,312.9 MiB |
| Reconstruction and comparison time, excluding downloads | 7.885 seconds |

The two checkpoint files encode the same tensor state. Different archive member
names explain why comparing whole-file hashes initially suggested a discrepancy.
No numerical tolerance was needed. The served file hash also matches the
training summary, index bundle, and a freshly retrieved live `/v1/info` response.
This closes the checkpoint identity gap without retraining or rerunning retrieval
benchmarks. Authenticated Cloud Run revision/image and log access remain separate
unverified checks.

The recorded training source commit is
`4635228b97cf4f5f935c3d62858965be9cb2e0d6`. Its `lora.py`, `train.py`, and evaluator
`models.py` match the reviewed versions byte-for-byte. `build_checkpoints` is also
unchanged; the later `evaluate.py` change only names Markdown summary outputs.
The reconstruction used PyTorch 2.5.1+cpu, torchvision 0.20.1+cpu,
open_clip_torch 2.29.0, timm 1.0.31, Transformers 4.47.1 and safetensors 0.8.0.
It does not claim full training-container package or CUDA parity. A Transformers
cache-migration warning was non-fatal; offline reconstruction succeeded.

Evidence:

- [Per-tensor comparison and recorded file identities](checkpoint-equality/comparison.json)
- [Downloaded input sizes and SHA-256 values](checkpoint-equality/inputs.json)
- [Archive-content comparison](checkpoint-equality/archive-comparison.json)
- [Fresh live service metadata](checkpoint-equality/live-info.json)
- [Original selected-run evaluation record](checkpoint-equality/selected-evaluation.json)
- [Offline reconstruction script](checkpoint-equality/reconstruct.py)

To reproduce on Linux with the listed dependencies and the three already-downloaded
inputs in `/path/to/assets`, from the repository root:

```bash
PYTHONPATH=src/model-finetune:src/glimpse-eval/src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python reports/ms3/2026-11-14/submission-fixes/checkpoint-equality/reconstruct.py \
  --assets /path/to/assets --out /path/to/fresh-verification-output
```

The script checks all three input hashes before use. It performs no downloads,
cloud writes, inference, or training. Model artifacts are excluded from Git.
