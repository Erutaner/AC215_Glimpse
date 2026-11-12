# Resumed preparation report, November 11, 2026

Full benchmarking readiness is blocked by a system-memory limit breach while
loading CLIP ViT-L/14. The guard terminated that process. Further model execution
stopped as requested. The exact loading-memory cause remains unresolved.

## Completed preparation

SigLIP tokenizer construction and execution passed through OpenCLIP 2.29.0's
configured ViT-B-16-SigLIP tokenizer. The wrapper is HFTokenizer and its backend
is T5TokenizerFast. Two actual inputs produced a 2 x 64 integer tensor with IDs
inside the model vocabulary. No additional dependency was required. Evidence is
siglip-tokenizer.json and tokenizer stdout/stderr logs.

Both MS2-source COCO parquet shards and all four candidate weight files are
cached and verified against published SHA-256 values. assets.json in the parent
report directory records repositories, immutable revisions, file sizes and hashes.
Downloading was sequential and finished before inference started. A separate
small dataset-server metadata request timed out. The actual local Parquet schema
and first row were then inspected successfully, and preparation used those files.

The source is nlphuji/mscoco_2014_5k_test_image_text_retrieval, conversion ref
refs/convert/parquet, revision fb42856fbf2ecad4d1382679f0abb33cab9fc952,
TEST/test/0000.parquet and TEST/test/0001.parquet. This is COCO 2014 Karpathy 5K
test, matching MS2. It is distinct from Wendy's val2017 conversion example.

The adapter uses PyArrow iter_batches(batch_size=1, use_threads=False), retains
compressed image bytes for one row, and fully decodes and closes one image at a
time. All 5,000 images are readable and unique by official cocoid. It validates
filename/ID agreement, test/val2014 source membership, per-caption sentence IDs,
internal image associations, caption_meta alignment and manifest-relative paths.
Every caption is preserved verbatim, including whitespace and repeated text.

There are 25,010 captions. 4,990 images have five captions and 10 have six.
Zero images/captions were dropped. The manifest is
`data/coco_karpathy5k/coco_karpathy5k_test.jsonl`, SHA-256
`7ad63d7485289b36b218dd1b1577d48688cb79fabd6fdab1ba724afebff622fd`.
Use the complete 5,000-image gallery for every comparable full COCO evaluation.
coco-provenance.json and coco-image-checksums.json record detailed identities.

## Smoke results and blocker

The fixed TextCaps development manifest remains byte-identical, SHA-256
7dac7d490f177322b8e60ad1dd36ca55b0bbe3c307ea4c7624d553e3c9840fd8.
It contains 100 images and 500 captions. Official validation remains separate.
These small-subset results are smoke tests and cannot establish model selection.

| Model | Outcome | Text-to-image R@1 / R@5 / R@10 |
|---|---|---|
| OpenAI CLIP ViT-B/32 | passed | 79.8% / 96.8% / 98.4% |
| OpenAI CLIP ViT-L/14 | system-memory guard stopped loading | unavailable |
| LAION OpenCLIP ViT-B/32 | pending after guard stop | unavailable |
| SigLIP ViT-B/16 | tokenizer passed; model evaluation pending | unavailable |

B/32 image-to-text R@1/R@5/R@10 is 93.0%/99.0%/100.0%. Wendy's evaluator produced
metrics, image-cluster confidence intervals, NPZ ranks and slice metrics. The
report wrapper also saved 500 query-rank records, eight top-five examples,
versions, weight hashes, actual activation/tokenizer checks, finite unit-norm
embedding checks and image-caption alignment. B/32 used 24 QuickGELU modules,
100 x 512 image embeddings and 500 x 512 text embeddings. Its architecture-aware
fingerprint and image/text cache keys are saved. Embedding caching was disabled.
Inference used HF_HUB_OFFLINE=1 after all required asset downloads completed.

Each model launch uses a separate process, image batch size 8 and one loader
thread. Only B/32 finished. Its process exited before L/14 launched. B/32's
minimum sampled available RAM was 2.153 GiB and peak commit utilization 81.641%.
Its peak sampled task-child resident memory was 1,148 MiB. The runtime JSON also
records the process's Windows peak resident counter and CUDA allocation peak.

At 16:25:04 ET, the L/14 guard sampled only 5,701,632 bytes (5.44 MiB) available
physical RAM and 99.063% committed memory. GPU usage at that sample was
2,909/8,188 MiB. Peak sampled task-child resident memory was 2,288 MiB. The
Python child had 7,569,555,456 private bytes at the final sample. The guard
terminated the task's child processes and launcher. The terminal condition was
system RAM/commit pressure. No model metrics or model-loading traceback were
produced before termination. A CUDA OOM was not reported, so a batch-size retry
was not attempted.

The monitor samples approximately every two seconds and includes CIM/GPU-query
latency. This interval allowed a substantial overshoot between observations.
The guard stopped the process after detecting it, and did not prevent the spike.
This limitation and the unresolved loading-memory demand block readiness for
L/14/full four-model benchmarking. After termination, a fresh check recorded
5.916 GiB available RAM and 71.106% commit, and both task PIDs were gone.

The 3 GiB launch requirement was retained. COCO initially paused at 2.83 GiB
available RAM, then launched after a new measurement exceeded 3 GiB. The runtime
stop thresholds remain below 1 GiB available RAM or above 90% commit. Download
and tokenizer monitoring initially sampled the Windows Python launcher rather
than its interpreter child. Later COCO and model logs include child process
memory and GPU usage. System memory was monitored throughout.

## Changes and verification

QuickGELU registry corrections were preserved. Real B/32 activations passed.
L/14 activation verification remains pending because loading was interrupted.
Model image files and RGB copies are now explicitly closed. Model construction
passes the selected device to OpenCLIP to avoid an unnecessary full host model
copy before transfer, while retaining its model-specific transforms/tokenizer.
These changes reproduce the earlier B/32 smoke scores.

Added bounded COCO adapter and tests, isolated tokenizer/asset preparation entry
points, a guarded PowerShell process launcher, and per-model smoke checks.
The smoke script retains its earlier default B/32 entry point and supports the
four candidate names with per-model output directories. Wendy's metric,
bootstrap, slice and comparison implementations are reused.

All 29 relevant tests pass, including the 21 supplied tests. uv pip check passes
for all 76 installed packages. Installed versions remain torch 2.6.0+cu124,
torchvision 0.21.0+cu124, OpenCLIP 2.29.0, Transformers 4.47.1, Hub 0.36.2,
tokenizers 0.21.4 and PyArrow 21.0.0. requirements-windows.txt remains the current
successfully installed environment record. No additional package was installed
in this resumed task. The original TextCaps split IDs, five manifests, validation
report and memory-efficient validator match the saved SHA-256 values. Full
TextCaps pixel validation was reused and was not repeated.

## Executed commands

From the MS3 checkout, in native Windows PowerShell

```powershell
& ./scripts/ms3/run_preparation.ps1 -Task tokenizer
& ./scripts/ms3/run_preparation.ps1 -Task assets
& ./scripts/ms3/run_preparation.ps1 -Task coco
& ./scripts/ms3/run_preparation.ps1 -Task smoke -Model clip-vit-b32 -BatchSize 8
& ./scripts/ms3/run_preparation.ps1 -Task smoke -Model clip-vit-l14 -BatchSize 8
$env:PYTHONUTF8 = '1'
& .venv/Scripts/python.exe -m pytest src/glimpse-eval/tests tests -q
$env:UV_CACHE_DIR = 'C:/Users/Romy/AppData/Local/AC215-Glimpse/uv-recovery-20261111'
uv pip check --python .venv/Scripts/python.exe
```

The monitor sets HF_HOME to the checkout's .cache/huggingface and disables Xet.
Tokenizer and asset stages have network access. Smoke subprocesses are offline.
Completed task records are preserved. Direct adapter entry points for inspection
or a separately authorized reproduction are preparation_task.py tokenizer,
fetch_preparation_assets.py, and prepare_coco_karpathy.py. Model output paths,
actual arguments and exit status are recorded in each task-result JSON. Further
model execution requires resolving the L/14 memory issue and a new decision to
resume, under the user's stop-on-failure instruction.

## Handoff

Wendy can review the expanded wendy-changes.patch against the original ZIP.
Romy has a validated Karpathy 5K manifest and a verified SigLIP tokenizer. The
current four-model smoke table is incomplete. Investigate L/14 loading-memory
behavior in a separate authorized task before restarting the remaining model
sequence or full benchmarks. Keep the provisional TextCaps split policy until
its team decision is recorded. Dataset publication, full content-leakage review,
fine-tuning and final evaluation remain later team steps.
