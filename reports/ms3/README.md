# Milestone 3 preparation

## Current: intermediate MS3 publication checkpoint, November 12

The reviewed work is published on the milestone3 feature branch. See the
[current publication/Ji handoff](2026-11-12/publication/README.md) for the saved
train/development ZIP, original and GCS-path manifest identities, and verified
shared TextCaps/Karpathy locations. Shared images already exist; Ji needs the
saved split manifests rather than the original shared textcaps_train.jsonl,
which includes development images. SigLIP remains the leading baseline; final
selection awaits fine-tuned comparisons. Near-duplicate auditing remains pending.

## Completed: full baselines imported and recovery fixes integrated

All eight full baseline combinations and four separate smoke combinations were
imported from the supplied cloud handoff and verified locally against saved ranks,
model/data/configuration identities and local manifest caption associations.
SigLIP leads the Recall point estimates on both full datasets; this is baseline
evidence for fine-tuning comparisons, not final model selection. Train/dev/final
IDs and recorded exact-byte image hashes are disjoint; a near-duplicate audit is
still pending. Saved splits, evaluator definitions and the environment are unchanged.

Use [the current baseline and Ji handoff](2026-11-11/baseline-integration/README.md)
for full comparisons, integrated recovery/resume behavior, exact training and
evaluation inputs, executed checks and remaining fine-tuning evaluation. The
sections below are historical preparation records. No inference or paid work was
rerun during this local integration, and no commit/push was made.

## Historical: GCP Spot baseline preparation, November 11

Prepared for the user-confirmed personal project **ac215-508622 / us-central1**,
using explicit SPOT, one n1-highmem-8 / T4, fixed 100-image smoke then eight full
model-dataset combinations. The portable full bundle contains 2,196 TextCaps dev
and 5,000 COCO Karpathy test images with all 25,010 COCO captions. Each combination
runs separately and uploads immediately into a unique attempt directory. Existing
models, QuickGELU, precision, metrics, saved splits, caches and DVC remotes remain
unchanged. No paid cloud work or local inference was launched.

**Use [the current Spot handoff](2026-11-11/spot-plan/README.md)** for exact setup,
build, upload, smoke/full, monitoring/cancellation and rerun commands, costs,
remaining approvals, and Ji's comparison-table exporter. The earlier remote-plan
project/target commands below are historical and are superseded by this handoff.

## Remote evaluation preparation, November 11

Remote smoke orchestration, a Linux CUDA container/lock, a portable 100-image
bundle and a parameterized single-worker Vertex job renderer are prepared under
`scripts/ms3/remote/`. Static loader review confirms CPU checkpoint/model-storage
overlap and FP32 loading with FP16 encoding autocast, while the exact L/14 host
memory spike remains unresolved. Existing local model results are preserved.
The documented project/region/bucket are glimpse-512102, us-central1 and
gs://glimpse-512102-data. No authenticated cloud inventory or Docker build could
be performed here. A live GPU execution target, worker identity, registry,
quota/capacity and spending/runtime limits require confirmation. Detailed
commands, data/DVC handoff, validation and cost assumptions are in
`2026-11-11/remote-plan/README.md`. No local model inference was resumed.

## Resumed preparation status, November 11

COCO Karpathy 5K preparation passed with 5,000 unique readable images and 25,010
captions. The configured SigLIP tokenizer constructed and executed successfully.
All candidate assets are cached and checksum-verified. CLIP B/32 passed the fixed
100-image/500-caption smoke evaluation. CLIP L/14 crossed the system-memory
limits during loading and was terminated by the monitor. Available RAM reached
5.44 MiB and commit 99.063 percent between sampling intervals. Further model
execution stopped. Full four-model benchmarking readiness remains blocked.
Detailed evidence, exact commands and completed work are recorded in
`2026-11-11/resumed/README.md` and `readiness.json`. All 29 tests and the
76-package dependency check pass. Original TextCaps memberships are preserved.

## Dependency recovery completed, November 11

The explicitly authorized corrected attempt installed Transformers 4.47.1,
tokenizers 0.21.4 and Hugging Face Hub 0.36.2. PyArrow 21.0.0 was then installed
separately. CUDA Torch 2.6.0+cu124, torchvision 0.21.0+cu124 and all other existing
package pins were preserved. All 76 installed packages pass the consistency
check. Separate Transformers/AutoTokenizer and PyArrow imports and a CUDA tensor
operation passed. The successfully installed versions are pinned in
requirements-windows.txt, with the historical requirements preserved in the
recovery directory.

The process launcher now uses checkout-relative arguments and retains the
Windows process handle for reliable exit-code capture. The corrected dry run
passed through the same launcher used for installation. Minimum sampled RAM
was 3.548 GiB available and maximum commit was 72.064 percent during installation.
The cache-rename failure did not recur. Previous launch-error logs and markers
remain retained. Exact commands, versions, checks and memory measurements are in
`2026-11-11/dependency-recovery/README.md`. COCO/model-evaluation work is suspended.

This is a bounded preparation run, not a model-selection experiment. Wendy owns
`src/glimpse-eval`; Romy owns dataset preparation, splits and candidate evaluation.
Use the same evaluator for base models, fine-tuned models and final selection.
Do not interpret a 100-image smoke-test score as a full-benchmark score.

## Completed run: 2026-11-10

All five official downloads passed their publisher MD5 checks; SHA-256 values
are in `sources.json`. All 25,119 extracted images passed full pixel decoding,
with zero omissions. The 121-image pilot included the 20 largest images. Full
validation took 122.19 seconds; peak resident memory was 142.69 MiB and final
resident memory was 51.54 MiB. See `image_validation_pilot.json`,
`image_validation_full.json`, and `largest_images.json`. Per-image before/after
decode logs retain SHA-256 identities locally and are Git-ignored; compact
summary reports remain visible to Git.

| Manifest | Images | Unique captions |
|---|---:|---:|
| Official training | 21,953 | 109,674 |
| Provisional training | 19,757 | 98,701 |
| Provisional development | 2,196 | 10,973 |
| Official validation, held for final evaluation | 3,166 | 15,808 |
| Development smoke subset | 100 | 500 |

No images or unique captions were dropped or truncated. There were 91 repeated
primary captions in official training and 22 in validation: after deduplication,
these images have four unique captions, while the others have five. All image
IDs had OCR records; empty OCR tokens still invoke Wendy's documented heuristic
(3,143 training captions and 419 validation captions). See `validation.json`.
The original failed run had not saved split IDs. The unchanged seed-42 algorithm
has now generated them; subsequent preparation refuses any membership change.

**Smoke only**, CLIP ViT-B/32 OpenAI QuickGELU, CUDA, batch 8, cache disabled:

| Direction | R@1 | R@5 | R@10 | MRR | Median rank |
|---|---:|---:|---:|---:|---:|
| Text to image | 79.8% | 96.8% | 98.4% | 0.8728 | 1 |
| Image to text | 93.0% | 99.0% | 100.0% | 0.9561 | 1 |

Image encoding took 1.43 s, text encoding 0.42 s, ranking 0.03 s; total evaluator
wall time including model loading/statistics was 12.64 s. The separate process
ran after full validation and annotation preparation exited. Cached weights
were used with `HF_HUB_OFFLINE=1`; no assets or environment were reinstalled or
redownloaded during recovery. `smoke/` contains metrics and 95% cluster-bootstrap
intervals, NPZ ranks, 500 readable query-rank records, eight top-five examples,
runtime/package details and the cached weight SHA-256.

Checks executed: 21 supplied tests plus 3 preparation tests passed; the installed
73-package environment passed `uv pip check`; split membership, preservation of
all captions/metadata, seed-42 selection, manifest checksums, rank-file alignment,
and example membership passed the final artifact checks (`artifact_checks.json`).
MS2 and DVC configuration are unchanged; no commits or pushes were made.

To reproduce using the existing environment/assets, from the MS3 repository root:

```powershell
$env:PYTHONUTF8 = '1'
$env:HF_HUB_OFFLINE = '1'
& .venv/Scripts/python.exe scripts/ms3/validate_images.py pilot
& .venv/Scripts/python.exe scripts/ms3/validate_images.py full
& .venv/Scripts/python.exe scripts/ms3/prepare_textcaps.py
& .venv/Scripts/python.exe scripts/ms3/smoke.py
& .venv/Scripts/python.exe -m pytest src/glimpse-eval/tests tests/test_ms3_preparation.py -q
```

Changed files: `.gitignore`; vendored `src/glimpse-eval/` (two documented changes
relative to Wendy's ZIP, in `wendy-changes.patch`); `scripts/ms3/` download, setup,
preparation, validation and smoke wrappers; `tests/test_ms3_preparation.py`; and
the reports/evidence in this directory. Large datasets, environments and model
caches stay local and ignored. The earlier failed decode log is retained as
`preparation.log`; the completed annotation run is `preparation-recovery.log`.

## Provenance and workspace

- Independent clone: `https://github.com/Erutaner/AC215-Glimpse.git`.
- Remote inspection found only `milestone2`; preparation branch is
  `ms3-preparation`, based on `048390f3b7ba677699a8cc62d3c5ff47c1794f91`.
- MS2 was a clean read-only reference. No commits, pushes or remote changes.
- Wendy's input is `MS3/glimpse-eval.zip`, SHA-256
  `202d23a367b189b814512a1fd1299899ac4c44798c0f886f10c6044fed8b14a6`.
  Its source and supplied tests are copied to `src/glimpse-eval`.
- Official source: https://textvqa.org/textcaps/download/ . Individual URLs,
  byte lengths, publisher MD5 where exposed, and computed SHA-256 hashes are
  recorded in `sources.json` only after successful verification.

## Local execution

Commands run in native Windows PowerShell 5.1, from the MS3 repository root.
They do not run in WSL, Docker or the cloud. Initial free disk: 277,312,159,744
bytes (258.3 GiB). GPU: NVIDIA RTX 4060 Laptop, 8,188 MiB, driver 566.24.
uv: 0.12.13. Isolated Python: 3.12.14 under `MS3/.cache/python`; environment:
`MS3/AC215-Glimpse/.venv`. Standard cache inspection found Qwen weights but no
reusable CLIP weights, and no TextCaps artifacts in MS2. This was a scoped cache
inspection, not a scan of every disk or Docker volume.

Wendy's uv source rule selects CPU PyTorch on Linux. This run uses an explicit
Windows CUDA 12.4 wheel, subject to a successful `torch.cuda.is_available()` and
allocation check. Merely seeing `nvidia-smi` is not proof of CUDA-enabled PyTorch.
The smoke report records the device actually used. Its image batch size is 8,
text batch size 32, workers 2, seed 42, and 1,000 bootstrap resamples.

## Reproduction

From `MS3/AC215-Glimpse`, in PowerShell:

```powershell
$env:PYTHONUTF8 = '1'
$env:UV_CACHE_DIR = "$PWD/../.cache/uv"
$env:UV_PYTHON_INSTALL_DIR = "$PWD/../.cache/python"
$env:UV_CONCURRENT_DOWNLOADS = '1'
$env:UV_CONCURRENT_INSTALLS = '1'
uv python install 3.12.14
uv venv .venv --python 3.12.14
# For an existing environment, skip the venv creation command.
uv pip install --python .venv/Scripts/python.exe --link-mode copy -e src/glimpse-eval pytest
& .venv/Scripts/python.exe scripts/ms3/setup_models.py
```

The initial CUDA install through the cu124 index failed when its alternate
`download-r2.pytorch.org` host did not resolve. The primary
`download.pytorch.org` URL responded successfully. A direct-wheel install avoids
that redirect. Exact installed dependency versions, when installation succeeds,
are saved in `requirements-windows.txt`; the editable local evaluator is installed
separately. Do not run `uv sync` expecting it to reproduce a custom wheel selection.

```powershell
& .venv/Scripts/python.exe scripts/ms3/download.py
# Fresh checkout only: extract the verified ZIP. Skip for existing extracted images.
& .venv/Scripts/python.exe -m zipfile -e data/textcaps/downloads/train_val_images.zip data/textcaps/images
& .venv/Scripts/python.exe -m pytest src/glimpse-eval/tests tests/test_ms3_preparation.py -q
& .venv/Scripts/python.exe scripts/ms3/validate_images.py pilot
& .venv/Scripts/python.exe scripts/ms3/validate_images.py full
& .venv/Scripts/python.exe scripts/ms3/prepare_textcaps.py
& .venv/Scripts/python.exe scripts/ms3/smoke.py
```

Set `PYTHONUTF8=1` before starting Python: Wendy's package uses default text-file
encoding, while TextCaps contains Unicode. No system encoding changes are needed.
Model weights are cached locally under `.cache/`; **embedding caching is disabled**.
No W&B logging is enabled.

Run these steps sequentially. For the current prepared checkout, reuse the
environment, downloads, extracted images and cached model weights; no setup or
download command is needed. Pixel validation runs in a fresh process without
annotation graphs, NumPy arrays or model objects. It fully decodes one image in
its native mode, explicitly closes it, and records progress and Windows process
memory every 500 images. The pilot includes the 20 largest images plus a
deterministic spread across the archive. Before each decode the flushed JSONL
log records image ID, path, dimensions, mode, size and SHA-256. Failures save the
exact traceback and current image and stop, without omission or automatic retry.

The earlier combined preparation pass failed at Pillow `im.load()` ->
`Image.core.new(self.mode, self.size)` with `MemoryError`; its log did not record
the offending image or process memory, so neither can be reconstructed reliably.
It retained annotation/caption/OCR structures during pixel allocation. Memory
pressure is the supported diagnosis, not image corruption; the precise allocation
limit was not recorded. The largest image (6000 x 4000 RGB) passed the new pilot.
Annotation preparation now performs no pixel decoding, checks file SHA-256 against
the completed full-validation log, and refuses to change previously saved split IDs.

## Small framework corrections

1. The supplied converter test asserted a literal `/`-separated path suffix,
   failing on Windows. It now compares `Path.parts`; no loader behavior changed.
2. OpenCLIP 2.29.0's `ViT-B-32`/`ViT-L-14` configs use GELU, while its OpenAI
   pretrained metadata specifies QuickGELU and warns on mismatches. The two
   OpenAI registry entries now use `-quickgelu` architecture names, matching MS2
   and the pretrained weights. This changes their encoder fingerprints, preventing
   reuse of embeddings from the wrong activation configuration. No metrics,
   statistical tests or slice logic were replaced.

The smoke script is a reporting wrapper around the supplied evaluator, not a
replacement evaluator. Additional tests cover image-grouped split preservation,
order independence, partial-download reconstruction and the OpenAI registry mapping.

## Data rules

The official shared image archive is 7,072,297,970 bytes. Downloads keep resumable
partials and, for the large archive, completed 128 MiB range chunks. Checksums
are verified before conversion. Extraction is under ignored `data/textcaps/images`.
The converter receives all source captions without an arbitrary five-caption cap.
Repeated references to the same caption are deduplicated using Wendy's existing
logic; the audit records exact counts. OCR is the corresponding Rosetta v0.2 split.
An empty OCR token list triggers Wendy's heuristic fallback, reported separately.

Validation asserts unique image IDs, complete official membership, nonempty
captions, exact caption/metadata alignment, preserved unique source captions,
readable image pixels and disjoint official train/validation IDs. A corrupt or
missing image is a hard failure, not a silently dropped record. `validation.json`
and `manifest_checksums.json` are produced only after the full check succeeds.

**Tentative pending the team meeting:** sort official training image IDs, shuffle
with Python `random.Random(42)`, allocate the first `ceil(N/10)` images to
development and the remainder to training. Keep all captions together. Keep
official validation separate for final evaluation. For the smoke test, sort dev
IDs by SHA-256 of `42:<image_id>` and take the first 100. Save all memberships in
`split_ids.json`. The smoke gallery itself has 100 images; it is not retrieval
against all development images.

The smoke runner delegates metrics, confidence intervals, slices and rank files
to Wendy's `cli.run_eval`. It captures those same embeddings in memory solely to
save eight query/top-five examples. It introduces no second metrics implementation.
`reports/ms3/smoke/` holds actual metrics, NPZ query ranks, examples and runtime
details after a successful run.

## COCO protocol selected, November 11

The user selected continuity with MS2. The adapter is implemented and validated.
Its source conversion revision is `fb42856fbf2ecad4d1382679f0abb33cab9fc952`.
Provenance and checksums are in `2026-11-11/resumed/coco-provenance.json`.
The portable manifest is `data/coco_karpathy5k/coco_karpathy5k_test.jsonl`.
All 25,010 source captions are preserved, including ten six-caption images.

MS2's `src/model-training/app/benchmark.py` defines `DATASETS['coco_5k']` using
the Hugging Face `nlphuji/mscoco_2014_5k_test_image_text_retrieval` parquet files.
`run()` calls `load_dataset('parquet', ...)` and reads image objects and caption
lists: this is **COCO Karpathy 5k**, not val2017.

Wendy's `prepare.coco()` instead consumes COCO-format `images`/`annotations`
JSON and local filenames for **val2017**. The implemented Karpathy adapter reads
the MS2 parquet source in one-row batches, exports stable official IDs and all
captions to Wendy's JSONL schema, and validates full image decoding and paths.
val2017 and Karpathy 5k remain distinct benchmark protocols.

## DVC recommendation (not executed)

Existing `.dvc/config` defaults to public HTTPS read access at
`https://storage.googleapis.com/glimpse-512102-data/dvc`; `gcs` points to the same
bucket's `dvc` prefix for maintainers. Existing outputs are `data/raw/library`
and `data/eval`. These settings and pointers are untouched.

Next, after the team agrees on splits and storage, version immutable TextCaps
annotations/OCR, extracted images, and derived manifests separately with DVC.
Keep downloader/converter scripts, provenance/checksum reports, split policy and
compact split-ID files in Git. Use relative image paths in manifests. Avoid storing
both ZIP and extracted images in the remote unless the team explicitly wants
the duplicate storage; checksum the ZIP and document its official source instead.

The current broad `data/textcaps/` ignore is a temporary local safeguard. Before
`dvc add`, replace it with output-specific ignore rules, so `.dvc` pointers inside
the directory remain visible to Git/DVC. Track manifests individually if retaining
Wendy's sibling `.jsonl.dvc` fingerprint discovery. A future DVC pipeline should
declare raw sources, preparation script, seed and manifests as explicit dependencies,
parameters and outputs. Do not push data until storage/access is agreed. No DVC
remote has been added or changed here.

## Team meeting handoff

- Wendy: retain this framework as the shared contract; review data audit and any
  documented execution fixes before candidate comparisons.
- Romy: confirm provisional train/dev memberships, caption deduplication policy,
  OCR/heuristic coverage, and the 100-image smoke evidence.
- Team: COCO Karpathy 5k is selected; agree primary metric, minimum
  practical improvement, speed constraints and comparison protocol **before**
  examining final-validation scores.
- Use development for candidate decisions and tuning. Freeze the final model
  before official-validation evaluation. Agree how final validation supports
  reporting without repeated tuning. Before training, run Wendy's exact/near-image
  leakage audit across train/dev/final sets; unique IDs alone do not rule out
  visually duplicated images. No full duplicate-content audit is claimed here.
- Fine-tuning, cloud provisioning, data uploads and remote changes are deferred.
