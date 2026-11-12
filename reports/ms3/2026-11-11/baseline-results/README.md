# MS3 baseline evaluation handoff

Completed 2026-11-12 UTC (2026-11-11 Boston). Four models, two full evaluation datasets. This is a baseline comparison for fine-tuning decisions, not final model selection.

## Results

Recall values below are percentages. CSV/JSON values use fractions. T2I = text to image; I2T = image to text.

| Model | Dataset | T2I R1 / R5 / R10 | I2T R1 / R5 / R10 | Worker seconds |
|---|---|---|---|---:|
| clip-vit-b32 | coco-karpathy5k | 30.43 / 55.96 / 66.86 | 50.12 / 75.04 / 83.54 | 109.1 |
| clip-vit-b32 | textcaps-dev | 54.32 / 75.10 / 82.20 | 73.09 / 89.57 / 93.03 | 98.5 |
| clip-vit-l14 | coco-karpathy5k | 36.52 / 61.02 / 71.12 | 56.38 / 79.32 / 86.66 | 213.1 |
| clip-vit-l14 | textcaps-dev | 66.45 / 82.55 / 88.15 | 83.38 / 93.72 / 96.68 | 140.5 |
| openclip-vit-b32-laion2b | coco-karpathy5k | 39.36 / 65.41 / 75.63 | 56.32 / 79.84 / 87.14 | 85.6 |
| openclip-vit-b32-laion2b | textcaps-dev | 63.75 / 81.14 / 86.61 | 78.37 / 91.21 / 95.31 | 58.5 |
| siglip-vit-b16 | coco-karpathy5k | 47.77 / 72.42 / 81.02 | 65.76 / 85.50 / 91.28 | 96.6 |
| siglip-vit-b16 | textcaps-dev | 73.73 / 87.70 / 91.84 | 87.11 / 95.58 / 97.68 | 64.9 |

SigLIP has the highest point estimates for all six Recall metrics on both datasets. No paired significance tests were run for this handoff. Fine-tuned models must be evaluated with the same protocol before final selection. Worker times are individual-run elapsed times, not controlled latency benchmarks; they exclude cloud allocation and retries.

## Fixed evaluation protocol

- TextCaps development: 2,196 images and 10,973 captions. Do not train on this development split. The existing preparation reports 19,757 training images and a separate 3,166-image official validation set; this archive contains neither training data nor final held-out results.
- COCO: MS2 Karpathy 5K source, 5,000 images and all 25,010 source captions. This is not COCO val2017 and not a five-fold 1K evaluation. Preserve caption/image associations and all source captions.
- Full-gallery retrieval in both directions; Recall@1/5/10, MRR, median rank, and saved bootstrap confidence intervals. Image-to-text uses the best-ranked correct caption. Strictly-greater ranking gives ties the optimistic rank.
- Seed 42, 1,000 bootstrap samples, batch size 8; Tesla T4, CUDA FP16 autocast, normalized FP32 embeddings. Check runtime.json for the complete configuration.
- OpenAI CLIP uses ViT-B-32-quickgelu and ViT-L-14-quickgelu; OpenCLIP uses ViT-B-32/laion2b_s34b_b79k; SigLIP uses ViT-B-16-SigLIP/webli.
- Smoke scores are kept separate. Each full row is one matching complete attempt selected by timestamp order, not by score. Exact source objects are in selected-results.json.

## What is included

- comparison/comparison-full.csv and .json: eight full rows, metrics/CIs and provenance. Smoke exports are separate.
- results/: selected raw metrics, ranks, runtime/hardware details, examples, process logs, and completion markers for 8 full + 4 smoke combinations.
- verified-summary.json and validation.json: compact results and independent checks. Recall/MRR were recomputed from saved ranks, rank counts/ranges checked, and caption-to-image alignment compared across all four models. Inference and bootstrap CIs were not rerun during collection.
- cloud-changes/: actual cloud recovery and resume scripts, job configuration, pinned assets/data inventory, and collection script.
- original-evaluation-code.tar.gz: original submitted source bundle. Apply/reconcile cloud changes before treating this original bundle as the final implementation.
- jobs/: terminal job states. SHA256SUMS.json records every other bundled file.

## Cloud fixes to reconcile into the repository

1. Replace mandatory nvidia-smi telemetry with optional telemetry; record hardware using PyTorch. Preserve the real CUDA tensor-operation preflight.
2. Preserve NVIDIA runtime PATH/library-path setup from resume-job-v2.json. Reuse the verified image digest; no image rebuild was needed for this recovery.
3. Run smoke then full on the same worker, with sequential model/dataset child processes and immediate result uploads.
4. On worker restart, skip only validated complete combinations with matching model weights, manifest, image digest, precision, batch size and seed. Upload completion markers last. Interrupted combinations rerun from their start.
5. Preserve the QuickGELU, tokenizer-dependency, bounded-memory validation, and COCO adapter fixes already present in the source bundle. Do not change retrieval semantics while integrating cloud recovery.

## Immediate handoff and remaining integration

Romy can send Ji the comparison and this archive now. Ji also needs the saved train/development split IDs and the prepared training manifests/data from the local MS3 workspace; this small archive deliberately excludes datasets and weights. Reuse the existing split, verify train/development overlap checks, and retain official validation for the agreed final evaluation.
Local Codex should reconcile these cloud-only changes into the current repository, add result/report files, verify meaningful resume/export tests, and prepare the change for review. Avoid replacing the whole checkout with the old code bundle. No inference, environment reinstall, or container rebuild is required simply to integrate results.
The team can compare multiple fine-tuned models if resources allow; these baseline scores do not require selecting only one model first.

## Cloud provenance

Project ac215-508622; region us-central1; final job 5316222635367989248. Result root gs://ac215-508622-ms3-eval/results/ms3-recovery-v1. The final job succeeded; earlier jobs are cancelled/failed. Managed evaluation workers have terminated; retained bucket/registry artifacts remain.
The source code includes account-specific GCS paths and service-account identifiers but no service-account private keys. Update paths/IAM for another account rather than sharing credentials.
