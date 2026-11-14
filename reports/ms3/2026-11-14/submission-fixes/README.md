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
- The previous audit found matching training, index, and live checkpoint file
  hashes, but evaluation rebuilt a merged checkpoint with a different file hash.
  File serialization differences alone do not establish unequal tensors. Tensor
  equality between the evaluated merged state and the served `merged.pt` remains
  unverified; an owner with the cached artifacts should publish an equality record.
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
3–5 GiB peak host RAM. Production comparison was not executed: approval review
blocked the download pending advance disclosure of resource requirements.

The Cloud Run console was also checked with the reviewing account: project
`glimpse-512102` returned "Permission denied (or the resource may not exist)."
Thus local `gcloud` installation is not a prerequisite for the tests above and
would not itself grant the missing project permissions. The successful live
API response remains separate evidence that the service processes requests.
