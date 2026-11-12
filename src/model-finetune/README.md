# model-finetune

LoRA fine-tuning of the Glimpse retrieval model on TextCaps, run as a Vertex AI
custom training job and tracked in Weights & Biases.

**Result.** The selected model is SigLIP ViT-B/16 with a rank-64 adapter (run
`ms3-siglip-b16-r64`). Text-to-image Recall@5 rose from 87.70 to 93.85 on the
TextCaps development set and from 72.43 to 74.57 on COCO Karpathy 5K.
On the official TextCaps validation split, which was reserved for one final
evaluation, it rose from 81.84 to 90.71 (+8.87, 95% interval [8.21, 9.55]).
Weights: `gs://glimpse-512102-data/runs/ms3-siglip-b16-r64/merged.pt`.

## Why this job exists

Glimpse finds a photo from a description. Personal libraries are full of photos
whose meaning is in their text: menus, signs, tickets, slides, screenshots.
CLIP-style models were trained on captions that rarely describe that text: 69%
of TextCaps captions mention text that is visible in the image, against 2.6% of
COCO captions.

This job teaches the model that kind of photo and then checks two things with
the team's evaluation package ([`glimpse-eval`](../glimpse-eval), by Wendy):

1. Retrieval on TextCaps should improve, most of all for captions that mention
   text in the image.
2. Retrieval on COCO should not drop, which shows the model did not forget
   ordinary photos.

LoRA (Hu et al., 2021) keeps the pretrained weights frozen and learns a small
low-rank update for the attention layers: one to five million trainable
parameters, 0.5% to 2.3% of the model. After training the update is folded back
into the weights, so the result is an ordinary checkpoint. Nothing changes in
how the embedding service or `glimpse-eval` load a model.

## Choosing the base model

Romy scored the four candidates without any fine-tuning
([baseline report](../../reports/ms3/2026-11-11/baseline-results/README.md)).
Text-to-image retrieval, percent:

| Model | TextCaps development: Recall@1 / @5 / @10 | COCO Karpathy 5K: Recall@1 / @5 / @10 | Weights |
|---|---|---|---|
| CLIP ViT-B/32 (OpenAI) | 54.32 / 75.10 / 82.20 | 30.43 / 55.96 / 66.86 | 0.61 GB |
| CLIP ViT-L/14 (OpenAI) | 66.45 / 82.55 / 88.15 | 36.52 / 61.02 / 71.12 | 1.71 GB |
| OpenCLIP ViT-B/32 (LAION-2B) | 63.75 / 81.14 / 86.61 | 39.36 / 65.41 / 75.63 | 0.61 GB |
| **SigLIP ViT-B/16 (WebLI)** | **73.73 / 87.70 / 91.84** | **47.77 / 72.42 / 81.02** | 0.81 GB |

SigLIP ViT-B/16 leads on both sets by more than the width of the confidence
intervals: on TextCaps development its Recall@5 is 87.70 [86.72, 88.59] against
82.55 [81.42, 83.63] for the runner-up, CLIP ViT-L/14, which is twice its size.

A zero-shot lead does not have to survive fine-tuning, so all four candidates
were fine-tuned (next section). The rule for the final choice: the highest
Recall@5 on TextCaps development after fine-tuning; between models that the
paired test cannot separate there, the higher Recall@5 on COCO Karpathy 5K;
then the smaller model.

## Results

Every run: adapters on the query and value projections of both towers, 5
epochs, learning rate 1e-4, seed 215, trained on the 19,757 training images of
the team's split. The epoch with the best Recall@5 on the development set is
kept. Rank is 16 unless the run name says otherwise. The batch is 256 for the
ViT-B/32 models, 128 for SigLIP and 48 for ViT-L/14, because 64 did not fit in
16 GB of GPU memory.

"Pretrained" and "fine-tuned" are scored by `glimpse-eval` in the same job, on
the same manifests, and compared with its paired bootstrap test.

**Text-to-image retrieval on `textcaps_dev`, pretrained -> fine-tuned (%)**

| Run | Model | Recall@1 | Recall@5 | Recall@5 change [95% CI] | Recall@10 | MRR |
|---|---|---|---|---|---|---|
| `ms3-siglip-b16-r64` | siglip-vit-b16 | 73.72 -> 83.24 | 87.70 -> 93.85 | +6.15 [+5.49, +6.83] | 91.83 -> 96.25 | 80.10 -> 88.01 |
| `ms3-siglip-b16-r16` | siglip-vit-b16 | 73.72 -> 82.59 | 87.70 -> 93.38 | +5.69 [+5.02, +6.38] | 91.83 -> 96.03 | 80.10 -> 87.46 |
| `ms3-clip-l14-r16-b48` | clip-vit-l14 | 66.47 -> 82.56 | 82.53 -> 93.91 | +11.38 [+10.50, +12.30] | 88.14 -> 96.32 | 73.87 -> 87.56 |
| `ms3-laion-b32-r16` | openclip-vit-b32-laion2b | 63.76 -> 71.01 | 81.14 -> 87.47 | +6.32 [+5.61, +7.05] | 86.60 -> 92.03 | 71.72 -> 78.47 |
| `ms3-clip-b32-r16` | clip-vit-b32 | 54.30 -> 68.51 | 75.09 -> 86.15 | +11.05 [+10.14, +11.99] | 82.20 -> 91.11 | 63.87 -> 76.47 |

**Text-to-image retrieval on `coco_karpathy5k_test`, pretrained -> fine-tuned (%)**

| Run | Model | Recall@1 | Recall@5 | Recall@5 change [95% CI] | Recall@10 | MRR |
|---|---|---|---|---|---|---|
| `ms3-siglip-b16-r64` | siglip-vit-b16 | 47.78 -> 49.84 | 72.43 -> 74.57 | +2.15 [+1.60, +2.68] | 81.02 -> 82.77 | 59.06 -> 61.11 |
| `ms3-siglip-b16-r16` | siglip-vit-b16 | 47.78 -> 50.28 | 72.43 -> 74.42 | +1.99 [+1.49, +2.48] | 81.02 -> 82.82 | 59.06 -> 61.39 |
| `ms3-clip-l14-r16-b48` | clip-vit-l14 | 36.54 -> 45.56 | 61.04 -> 70.16 | +9.12 [+8.44, +9.82] | 71.13 -> 79.03 | 48.16 -> 56.94 |
| `ms3-laion-b32-r16` | openclip-vit-b32-laion2b | 39.36 -> 40.66 | 65.41 -> 66.65 | +1.25 [+0.73, +1.76] | 75.61 -> 76.39 | 51.40 -> 52.66 |
| `ms3-clip-b32-r16` | clip-vit-b32 | 30.43 -> 38.76 | 55.98 -> 64.75 | +8.76 [+8.14, +9.39] | 66.88 -> 74.60 | 42.55 -> 50.86 |

**Recall@5 by whether the caption mentions text in the image**

| Run | Set | mentions_text=False | mentions_text=True |
|---|---|---|---|
| `ms3-siglip-b16-r64` | `textcaps_dev` | 80.20 -> 88.12 (+7.92 [+6.58, +9.29]) | 90.86 -> 96.27 (+5.41 [+4.66, +6.16]) |
| `ms3-siglip-b16-r64` | `coco_karpathy5k_test` | 72.35 -> 74.53 (+2.18 [+1.63, +2.73]) | 75.15 -> 76.23 (+1.08 [-1.69, +3.85]) |
| `ms3-siglip-b16-r16` | `textcaps_dev` | 80.20 -> 87.66 (+7.46 [+6.16, +8.77]) | 90.86 -> 95.80 (+4.94 [+4.20, +5.69]) |
| `ms3-siglip-b16-r16` | `coco_karpathy5k_test` | 72.35 -> 74.39 (+2.04 [+1.54, +2.54]) | 75.15 -> 75.31 (+0.15 [-2.48, +2.84]) |
| `ms3-clip-l14-r16-b48` | `textcaps_dev` | 72.41 -> 88.86 (+16.45 [+14.71, +18.20]) | 86.80 -> 96.05 (+9.24 [+8.32, +10.21]) |
| `ms3-clip-l14-r16-b48` | `coco_karpathy5k_test` | 60.91 -> 70.04 (+9.12 [+8.43, +9.82]) | 65.74 -> 74.85 (+9.10 [+5.99, +12.23]) |
| `ms3-laion-b32-r16` | `textcaps_dev` | 73.45 -> 81.31 (+7.86 [+6.42, +9.32]) | 84.39 -> 90.07 (+5.68 [+4.89, +6.47]) |
| `ms3-laion-b32-r16` | `coco_karpathy5k_test` | 65.29 -> 66.55 (+1.26 [+0.75, +1.78]) | 69.60 -> 70.52 (+0.93 [-1.96, +3.81]) |
| `ms3-clip-b32-r16` | `textcaps_dev` | 66.33 -> 80.51 (+14.18 [+12.40, +16.00]) | 78.79 -> 88.53 (+9.73 [+8.72, +10.75]) |
| `ms3-clip-b32-r16` | `coco_karpathy5k_test` | 55.89 -> 64.65 (+8.76 [+8.14, +9.40]) | 59.41 -> 68.21 (+8.80 [+5.82, +11.82]) |

**Training**

| Run | Model | Trainable parameters | Batch | Epochs (best) | GPU | Restarts |
|---|---|---|---|---|---|---|
| `ms3-siglip-b16-r64` | siglip-vit-b16 | 4,718,592 | 128 | 5 (5) | Tesla T4 | 1 |
| `ms3-siglip-b16-r16` | siglip-vit-b16 | 1,179,648 | 128 | 5 (5) | Tesla T4 | 1 |
| `ms3-clip-l14-r16-b48` | clip-vit-l14 | 2,162,688 | 48 | 5 (5) | Tesla V100-SXM2-16GB | 0 |
| `ms3-laion-b32-r16` | openclip-vit-b32-laion2b | 983,040 | 256 | 5 (4) | Tesla V100-SXM2-16GB | 0 |
| `ms3-clip-b32-r16` | clip-vit-b32 | 983,040 | 256 | 5 (5) | Tesla V100-SXM2-16GB | 0 |

**The choice.** After fine-tuning, CLIP ViT-L/14 and SigLIP ViT-B/16 cannot be
separated on TextCaps development: 93.91 against 93.85 Recall@5, a difference
of +0.06 [-0.47, +0.62] (`scripts/compare_runs.py`). On COCO, SigLIP is ahead
by 4.41 points [3.75, 5.11], and it is half the size. Between the two SigLIP
runs, rank 64 beats rank 16 on TextCaps development by 0.46 points [0.23, 0.70]
and ties it on COCO Recall@5 (+0.16 [-0.10, +0.42]). By the rule above the
selected model is **SigLIP ViT-B/16 with rank 64, run `ms3-siglip-b16-r64`**.

What the numbers show, and what they do not:

- **Fine-tuning helps every candidate.** OpenAI's CLIP models gain the most,
  about 11 points of Recall@5 on TextCaps and 9 on COCO. The models pretrained
  on LAION-2B and WebLI gain about 6 and 1 to 2.
- **Nothing was forgotten.** No model lost Recall@5 on COCO, a dataset it was
  not trained on.
- **The gain is not specific to text.** On TextCaps, for every model, captions
  that do not mention text in the image gained more than captions that do. The models
  mostly learned to match descriptive, human-written captions; these runs are
  no evidence that they read text in images better. Testing that needs queries
  that can only be answered by reading the text.
- **A bigger adapter helps a little.** Rank 64 has four times the parameters of
  rank 16 for 0.46 points on TextCaps, and it costs 0.43 points of Recall@1 on
  COCO [0.14, 0.73].
- **The pretrained numbers reproduce Romy's baseline**, which ran in another
  project with another container: 87.70 against 87.70 Recall@5 for SigLIP on
  TextCaps development, 55.98 against 55.96 for CLIP ViT-B/32 on COCO.
- **One seed per configuration.** The intervals cover which images are in the
  test set, not run-to-run variation of training. ViT-L/14 trained with a
  smaller batch than the others, which gives it fewer negatives per step.

### Final evaluation on the reserved split

The official TextCaps validation split (3,166 images, 15,808 captions) took no
part in training, in picking epochs or in choosing the model. It was scored
once, for the selected run, with
`python -m app.submit --module app.evaluate` (Vertex AI job 7308520112712056832):

| Text-to-image | Pretrained SigLIP ViT-B/16 | Fine-tuned (`ms3-siglip-b16-r64`) | Difference [95% CI] |
|---|---|---|---|
| Recall@1 | 67.03 | 77.37 | +10.34 [+9.58, +11.11] |
| Recall@5 | 81.84 | 90.71 | +8.87 [+8.21, +9.55] |
| Recall@10 | 86.76 | 93.68 | +6.92 [+6.34, +7.51] |
| MRR | 73.89 | 83.24 | +9.36 [+8.75, +9.98] |

Image-to-text Recall@5 went from 93.24 to 96.90. As on the development set,
captions that do not mention text in the image gained more (Recall@5 71.55 to
84.17) than captions that do (86.53 to 93.69). The gain here is larger than on
the development set (+6.15) because the validation images are harder for the
pretrained model: 81.84 against 87.70.

### Near-duplicate audit

The team's split had one open item: are there images on both sides?
`scripts/audit_split.py` ran `glimpse-eval`'s leakage check on the training
images against both evaluation sets (identical bytes, or a 64-bit difference
hash within 4 bits):

| Evaluation set | Identical files | Near-duplicate candidates | Share of the set |
|---|---|---|---|
| TextCaps development, 2,196 images | 0 | 38 images | 1.7% |
| COCO Karpathy 5K, 5,000 images | 0 | 19 images | 0.4% |

We looked at the 16 closest pairs. Five are the same photo, including three
photos that are in both TextCaps training (Open Images) and COCO: both datasets
draw on Flickr. One more is the same product in another colour. The other ten
are unrelated images with a similar coarse brightness pattern, which a 64-bit
hash cannot tell apart.

Leaving out the captions of all candidate images does not move the result
(`scripts/exclude_candidates.py`). For the selected run the Recall@5 gain is
+6.15 with them and +6.21 without on TextCaps development, +2.15 and +2.12 on
COCO; for `ms3-clip-b32-r16` it is +11.05 and +11.08, +8.76 and +8.77. The full
list is in
`gs://glimpse-512102-data/audits/ms3_seed42_near_duplicates.json`.

### Where everything is

| Run | W&B | Vertex AI job |
|---|---|---|
| `ms3-siglip-b16-r64` | [run](https://forge.coreweave.com/wandb/renaissancezj-harvard-university/glimpse/runs/ms3-siglip-b16-r64) | [5101474820323803136](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/5101474820323803136?project=glimpse-512102) |
| `ms3-siglip-b16-r16` | [run](https://forge.coreweave.com/wandb/renaissancezj-harvard-university/glimpse/runs/ms3-siglip-b16-r16) | [3921760416371310592](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/3921760416371310592?project=glimpse-512102) |
| `ms3-clip-l14-r16-b48` | [run](https://forge.coreweave.com/wandb/renaissancezj-harvard-university/glimpse/runs/ms3-clip-l14-r16-b48) | [4543028466529861632](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/4543028466529861632?project=glimpse-512102) |
| `ms3-laion-b32-r16` | [run](https://forge.coreweave.com/wandb/renaissancezj-harvard-university/glimpse/runs/ms3-laion-b32-r16) | [1185542167767023616](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/1185542167767023616?project=glimpse-512102) |
| `ms3-clip-b32-r16` | [run](https://forge.coreweave.com/wandb/renaissancezj-harvard-university/glimpse/runs/ms3-clip-b32-r16) | [8420293494161014784](https://console.cloud.google.com/vertex-ai/locations/us-central1/training/8420293494161014784?project=glimpse-512102) |

Each run's weights, adapter, config, data hashes, git commit, image digest and
evaluation files are in `gs://glimpse-512102-data/runs/<run>/`. The bucket is
readable without credentials, for example
`https://storage.googleapis.com/glimpse-512102-data/runs/ms3-siglip-b16-r64/summary.json`.
To rebuild the tables above: `python scripts/collect_results.py <run> ...`.

### Experiment tracking

Every training job logs to the W&B project `glimpse`: its config, then loss,
learning rate and throughput at each step and the development metrics after
each epoch. The evaluation that follows adds one W&B run per model and dataset
and one per paired comparison. The project is private, so the screenshots below
show what the links above lead to, for the selected run `ms3-siglip-b16-r64`.

Training: 770 steps in 5 epochs, with one Spot preemption that the job resumed
from. The dips in throughput are at the epoch boundaries, where the job stops
to score the development set.

![W&B training charts of ms3-siglip-b16-r64: learning rate, loss, logit scale, throughput, epoch](../../docs/screenshots/ms3/wandb-train-curves.png)

Development metrics. Step 0 is the pretrained model. Text-to-image Recall@5
goes from 87.87 to 93.96 and Recall@1 from 73.92 to 83.21. These curves are
computed during training on the resized 336-pixel copies of the images, so they
sit about 0.1 points above the reported numbers (87.70 and 93.85), which
`glimpse-eval` computes on the original files.

![W&B development charts: text-to-image median rank, Recall@5 and Recall@10](../../docs/screenshots/ms3/wandb-dev-metrics-1.png)

![W&B development charts: text-to-image Recall@1 and MRR, image-to-text median rank](../../docs/screenshots/ms3/wandb-dev-metrics-2.png)

The project page lists the evaluation and comparison runs. The table on the
right is the paired test on the reserved validation split: Recall@5 0.9071
against 0.8184, a difference of 0.0887 [0.0821, 0.0955].

![W&B project page with the list of runs and the paired-test table](../../docs/screenshots/ms3/wandb-project-runs.png)

### Earlier exploratory run

Before the team's split existed, run `textcaps-b32-r16-v2` (Nov 11) fine-tuned
CLIP ViT-B/32 on a split of our own and was scored on the official TextCaps
validation split and COCO val2017: Recall@5 went from 66.03 to 78.77 and from
54.77 to 63.32. It proved the pipeline, including a Spot preemption in the
first epoch that the job recovered from. It is not comparable with the tables
above (other training images, other evaluation sets), it played no part in
selecting the model, and its training images overlap the team's development
set, so it must not be scored on that set.

## How it fits together

```
public datasets --> scripts/ (run once) --> gs://glimpse-512102-data/datasets/
                                              |- textcaps/train_images/        25,119 originals
                                              |- textcaps/splits/ms3_seed42_*/ the team's train and development manifests
                                              |- coco/karpathy5k/              5,000 originals (published by Romy)
                                              |- manifests/*.jsonl             one line per image
                                              `- packs/textcaps_train_336.tar  training images, resized

python -m app.submit --> Vertex AI custom job (one Spot GPU)
                           1. fetch the manifests and the pack
                           2. zero-shot baseline on the development set
                           3. train LoRA; score the development set after every epoch
                           4. keep the best epoch, fold the adapter into the weights
                           5. glimpse-eval: pretrained vs fine-tuned on TextCaps development and COCO Karpathy 5K
                                |
        gs://glimpse-512102-data/runs/<run-name>/          Weights & Biases
          adapter.pt  merged.pt  summary.json                loss, learning rate, throughput,
          ckpt/       eval/before_after.md                   development metrics per epoch, eval runs
```

## Data

The job trains and tunes on the split Romy saved for the team (seed 42) and
evaluates on the sets her baseline comparison used, so fine-tuned numbers line
up with the baseline table.

| Role | Manifest in `gs://glimpse-512102-data/datasets/` | Size |
|---|---|---|
| Training | `textcaps/splits/ms3_seed42_58e3cac9/gcs/train.jsonl` | 19,757 images, 98,701 captions |
| Development: pick the best epoch, compare models | `textcaps/splits/ms3_seed42_58e3cac9/gcs/development.jsonl` | 2,196 images, 10,973 captions |
| Cross-dataset check | `manifests/coco_karpathy5k_test.jsonl` | 5,000 images, 25,010 captions |
| Reserved for the final evaluation | `manifests/textcaps_val.jsonl` | 3,166 images, 15,808 captions |
| Training pack | `packs/textcaps_train_336.tar` | all 21,953 TextCaps training images, 336 px short side, 1.07 GB |

Training and development together are the official TextCaps training split;
the two share no image. The official TextCaps validation split is the team's
reserved test set: TextCaps test captions are not public. It is scored once,
for the selected model.

All manifests are in the `glimpse-eval` format. The split manifests come from
Romy's preparation scripts (`scripts/ms3`); the official TextCaps and COCO
val2017 manifests come from `glimpse-eval prepare-textcaps` and `prepare-coco`
and are versioned with DVC (`data/finetune/*.jsonl.dvc`). The bucket copies are
what running jobs read.

The original images and the training pack were put in the bucket once, from
`src/model-finetune` (about 20 minutes on the dev VM, 20 GB of free disk):

```bash
bash scripts/fetch_datasets.sh      # download, extract, mirror the originals to the bucket
docker run --rm -v $HOME/ms3-data:/work -v $PWD/..:/src -w /src/model-finetune -e WORK=/work \
  python:3.12-slim bash -c "pip install -q numpy pillow && pip install -q --no-deps /src/glimpse-eval \
  && bash scripts/build_manifests.sh"   # official manifests + training pack
bash scripts/upload_manifests.sh    # publish them to the bucket
```

`scripts/audit_split.py` checks a split for images that appear on both sides;
see "Near-duplicate audit" above.

## Run it

All commands are run from the repository root unless noted.

### 1. Build and test the image

```bash
make finetune-image     # docker build -f src/model-finetune/Dockerfile -t $FINETUNE_IMAGE src
make finetune-test      # 51 unit tests on CPU, under a minute
```

The build context is `src/` because the image also installs `glimpse-eval`.
The tests cover the adapter maths (an adapted model and its merged checkpoint
give the same outputs), both losses, the data selection, and end-to-end
training runs with a tiny model, one of them interrupted and resumed.

### 2. Smoke test on any machine

```bash
docker run --rm -v $PWD/.cache:/cache $FINETUNE_IMAGE \
  --limit 400 --epochs 1 --batch-size 32 \
  --run-name smoke --output-dir /cache/runs --cache-dir /cache/work \
  --final-eval --eval-limit 60 --eval-cache /cache/emb
```

This trains on 400 images, tunes on 80 and evaluates on 60 per dataset. On four
CPU cores it takes about ten minutes; it only proves that every step works.

### 3. Train on Vertex AI

```bash
make finetune-push                          # needs: gcloud auth configure-docker us-central1-docker.pkg.dev
make finetune-submit RUN=my-clip-b32-run    # prints the job spec, the console link and the log command
```

`finetune-submit` calls `python -m app.submit`, which sends a custom job with
one `n1-standard-8` and one Spot T4 to `us-central1`. Arguments after `--` go
to the trainer. The selected model was trained with:

```bash
cd src/model-finetune
python -m app.submit --image $FINETUNE_IMAGE --run-name ms3-siglip-b16-r64 \
  --wandb-key-file ~/secrets/wandb-key.txt \
  -- --config configs/textcaps_lora.yaml --model siglip-vit-b16 --batch-size 128 \
     --lora-rank 64 --lora-alpha 128 --num-workers 8 --wandb --final-eval
```

`--accelerator NVIDIA_TESLA_V100` picks another GPU type; the project has Spot
quota for one T4 and one V100, so two jobs can run side by side.

The W&B key is read from a file outside the repository (or from
`WANDB_API_KEY`) and passed to the job as an environment variable. It is never
printed; `--dry-run` shows the spec with the key masked.

**Spot VMs.** A new project has no on-demand GPU quota for custom training, but
it has quota for one Spot T4. A Spot VM can be taken away at any time; Vertex AI
then restarts the job. The trainer saves a checkpoint every 50 steps and when it
receives SIGTERM, and a restarted job continues from that checkpoint with the
batches it would have seen, in the same W&B run. This works because the run
name fixes the checkpoint folder and the W&B run id. Reusing a run name with
different settings is refused.

### 4. Evaluate again, or at several adapter strengths

The training job already runs the evaluation when `--final-eval` is set. To
repeat it, or to score the adapter at reduced strength:

```bash
docker run --rm --entrypoint python $FINETUNE_IMAGE -m app.evaluate \
  --run-dir gs://glimpse-512102-data/runs/ms3-siglip-b16-r64 --gains 0.5,0.75,1.0 --wandb
```

A gain of 1 is the fine-tuned model and 0 the pretrained one. Because the
update is added to the weights, values in between interpolate the two models
exactly, which trades TextCaps gains against any loss on COCO.

`--manifests name=path,...` scores other sets, and `python -m app.submit
--module app.evaluate` runs the evaluation as its own Vertex AI job. The
reserved official TextCaps validation split was scored that way, with
`--manifests textcaps_val=gs://glimpse-512102-data/datasets/manifests/textcaps_val.jsonl`.

## What a run leaves behind

In `gs://glimpse-512102-data/runs/<run-name>/`:

| File | Content |
|---|---|
| `merged.pt` | State dict with the adapter folded in. Load with `glimpse-eval evaluate --checkpoint` or into the embedding service. |
| `adapter.pt` | The LoRA tensors (4 MB) and how they were made (model, rank, alpha, targets). |
| `summary.json` | Resolved config, data hashes, package versions, git commit, image, dev metrics per epoch, best epoch, timings. |
| `ckpt/last.pt`, `ckpt/best.pt` | Resumable state and the best adapter so far. |
| `eval/` | One JSON per model and dataset, the paired tests, and `before_after.md`. |

In W&B (project `glimpse`): one run of type `train` per job with the config
above, training loss, learning rate, images per second, and dev Recall@K and
MRR per epoch; the adapter as a model artifact; and the `eval` and `compare`
runs written by `glimpse-eval`.

Job logs are in Cloud Logging under the resource type `ml_job`:

```bash
gcloud ai custom-jobs stream-logs <job name printed by app.submit>
```

## Reproducing a run

A run is determined by its config, the data and the image:

- `summary.json` and the W&B config hold every hyperparameter, the SHA-256 of
  both manifests and of the pack, the git commit and the image URI.
- Dependencies are pinned in `uv.lock`; `open_clip_torch` is pinned to the
  version `glimpse-eval` uses so both build identical models.
- The training and development images are fixed by the saved manifests. The
  batch order, the caption used for each image and the crop of each image are
  functions of `(seed, epoch, image id)`. Two runs see the same inputs in the
  same order.

GPU arithmetic is not bit-identical between runs, so metrics repeat to within a
few hundredths of a point, not exactly.

## Design notes

- **Adapters as weight parametrizations.** `lora.py` attaches the update with
  `torch.nn.utils.parametrize`, so modules keep their class and forward code.
  One mechanism covers `nn.MultiheadAttention` (CLIP towers, SigLIP text tower)
  and timm's single `qkv` layer (SigLIP image tower). By default only the query
  and value projections are adapted, in both towers.
- **The loss follows the model.** CLIP models train with the softmax
  contrastive loss, SigLIP models with the pairwise sigmoid loss.
- **No horizontal flip, mild crops.** Mirrored text no longer matches its
  caption, and tight crops cut text off. Crops keep at least 80% of the image.
- **One caption per image per epoch**, so a batch never holds two captions of
  the same image as false negatives.
- **Activation check.** OpenAI's CLIP weights need the `-quickgelu` model
  configs. `open_clip` only warns when the plain config is used; the trainer
  turns that warning into an error.
- **Threads, not worker processes.** Pillow releases the GIL while decoding, and
  threads need no shared memory, which is scarce in managed containers.
- **Pretrained weights come from our bucket.** Downloading a checkpoint from
  the Hugging Face Hub took six to fourteen minutes from a training job on
  Nov 12. The first job that loads a model now saves the downloaded files to
  `cache/weights/` in the bucket; later jobs, and jobs restarted after a
  preemption, restore them in seconds (`app/weights.py`).

## Files

```
app/config.py     every hyperparameter; YAML file plus command-line overrides
app/lora.py       adapters: inject, save, load, merge at any gain
app/losses.py     CLIP and SigLIP losses
app/data.py       manifests, dev split, pack, seeded crops, threaded loader
app/pack.py       build the resized training pack
app/train.py      training loop, checkpoints, resume, W&B, export
app/evaluate.py   pretrained vs fine-tuned with glimpse-eval
app/submit.py     Vertex AI job spec and submission (standard library + gcloud)
app/weights.py    keep the pretrained weights in the bucket
configs/          default hyperparameters
scripts/          fetch_datasets.sh, build_manifests.sh, upload_manifests.sh: one-time data preparation
                  audit_split.py, exclude_candidates.py: near-duplicate audit and its effect on the result
                  collect_results.py, compare_runs.py: result tables and paired tests between runs
tests/            unit and end-to-end tests
```
