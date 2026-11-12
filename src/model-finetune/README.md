# model-finetune

LoRA fine-tuning of the Glimpse retrieval model on TextCaps, run as a Vertex AI
custom training job and tracked in Weights & Biases.

## Why this job exists

Glimpse finds a photo from a description. Personal libraries are full of photos
whose meaning is in their text: menus, signs, tickets, slides, screenshots.
CLIP-style models were trained on captions that rarely describe that text. In
our evaluation data only 2.6% of COCO captions mention text in the image,
against 69% of TextCaps captions.

This job teaches the model that kind of photo and then checks two things with
the team's evaluation package ([`glimpse-eval`](../glimpse-eval)):

1. Retrieval on TextCaps should improve, most of all for captions that mention
   text in the image.
2. Retrieval on COCO should not drop, which shows the model did not forget
   ordinary photos.

LoRA (Hu et al., 2021) keeps the pretrained weights frozen and learns a small
low-rank update for the attention layers: 0.98 M trainable parameters for CLIP
ViT-B/32, 0.65% of the model. After training the update is folded back into the
weights, so the result is an ordinary checkpoint. Nothing changes in how the
embedding service or `glimpse-eval` load a model.

## First result

Run `textcaps-b32-r16-v2` (Nov 11, 2026): CLIP ViT-B/32, rank 16 on the query
and value projections of both towers, 5 epochs, batch 256, learning rate 1e-4.
It trained for 13 minutes on one Spot T4. The VM was preempted once, in the
first epoch; the job restarted and continued from the checkpoint at step 50.

Text-to-image retrieval, pretrained against fine-tuned, on sets the model never
trained on. Values are percentages; the interval is the 95% paired bootstrap
interval of the difference.

| Evaluation set | Metric | Pretrained | Fine-tuned | Difference |
|---|---|---|---|---|
| TextCaps val, 3,166 images | Recall@1 | 46.43 | 60.17 | +13.73 [+12.87, +14.57] |
| | Recall@5 | 66.03 | 78.77 | +12.74 [+11.94, +13.55] |
| | Recall@10 | 73.82 | 85.41 | +11.59 [+10.84, +12.37] |
| | MRR | 55.68 | 68.76 | +13.08 [+12.40, +13.75] |
| COCO val2017, 5,000 images | Recall@1 | 30.36 | 37.62 | +7.26 [+6.63, +7.88] |
| | Recall@5 | 54.77 | 63.32 | +8.54 [+7.90, +9.19] |
| | Recall@10 | 66.11 | 73.28 | +7.17 [+6.56, +7.80] |
| | MRR | 42.14 | 49.65 | +7.51 [+7.00, +8.01] |

What this shows, and what it does not:

- **The model did not forget ordinary photos.** COCO did not drop; it improved
  by 8.5 points of Recall@5.
- **The gain is not specific to text.** On TextCaps, captions that mention text
  in the image gained 11.6 points of Recall@5 (71.48 to 83.07) and captions that
  do not gained 15.3 (54.08 to 69.35). Together with the COCO gain, this
  suggests the model mostly learned to match descriptive, human-written
  captions. This run is no evidence that it reads text in images better.
- **The pretrained numbers are in the expected range.** Our MS2 benchmark
  measured Recall@5 of 56.0 for this model on the COCO 5k Karpathy test split;
  here it scores 54.8 on val2017, a different set of 5,000 COCO images.
- **One configuration, one seed.** No hyperparameters were searched, and the
  base model was not yet chosen from the four candidates.

On the 1,000 dev images held out of the training split, Recall@5 went from
82.09 before training to 89.62, 90.56, 90.92, 91.02 and 91.06 after epochs one
to five; the fifth epoch was kept.

Everything behind these numbers is in
`gs://glimpse-512102-data/runs/textcaps-b32-r16-v2/` (`summary.json`,
`eval/before_after.md`) and in the W&B project `glimpse`, run
`textcaps-b32-r16-v2`.

## How it fits together

```
public datasets ──► scripts/ (run once) ──► gs://glimpse-512102-data/datasets/
                                              ├─ textcaps/train_images/   25,119 originals
                                              ├─ coco/val2017/             5,000 originals
                                              ├─ manifests/*.jsonl         one line per image
                                              └─ packs/textcaps_train_336.tar

python -m app.submit ──► Vertex AI custom job (one Spot T4)
                           1. fetch manifest + pack, hold out a dev set
                           2. zero-shot baseline on the dev set
                           3. train LoRA; score the dev set after every epoch
                           4. keep the best epoch, fold the adapter into the weights
                           5. glimpse-eval: pretrained vs fine-tuned on TextCaps val and COCO
                                │
        gs://glimpse-512102-data/runs/<run-name>/          Weights & Biases
          adapter.pt  merged.pt  summary.json                loss, learning rate, throughput,
          ckpt/       eval/before_after.md                   dev metrics per epoch, eval runs
```

## Data

| What | Where | Size |
|---|---|---|
| TextCaps training split | `datasets/manifests/textcaps_train.jsonl` | 21,953 images, 109,674 captions |
| TextCaps validation split | `datasets/manifests/textcaps_val.jsonl` | 3,166 images, 15,808 captions |
| COCO val2017 | `datasets/manifests/coco5k.jsonl` | 5,000 images, 25,000 captions |
| Training pack | `datasets/packs/textcaps_train_336.tar` | 21,953 images resized to a 336 px short side, 1.07 GB |

TextCaps test captions are not public, so the validation split is our test set.
It is never used during training: the job holds out 1,000 training images as a
dev set to pick the best epoch, chosen by a hash of the image id.

The manifests are in the `glimpse-eval` format and are produced by its own
`prepare-textcaps` and `prepare-coco` commands. They are versioned with DVC
(`data/finetune/*.jsonl.dvc`); the bucket copy is what running jobs read.

To rebuild the data from the public sources (about 20 minutes on the dev VM,
20 GB of free disk), from `src/model-finetune`:

```bash
bash scripts/fetch_datasets.sh      # download, extract, mirror the originals to the bucket
docker run --rm -v $HOME/ms3-data:/work -v $PWD/..:/src -w /src/model-finetune -e WORK=/work \
  python:3.12-slim bash -c "pip install -q numpy pillow && pip install -q --no-deps /src/glimpse-eval \
  && bash scripts/build_manifests.sh"   # manifests + training pack
bash scripts/upload_manifests.sh    # publish them to the bucket
```

## Run it

All commands are run from the repository root unless noted.

### 1. Build and test the image

```bash
make finetune-image     # docker build -f src/model-finetune/Dockerfile -t $FINETUNE_IMAGE src
make finetune-test      # 47 unit tests on CPU, under a minute
```

The build context is `src/` because the image also installs `glimpse-eval`.
The tests cover the adapter maths (an adapted model and its merged checkpoint
give the same outputs), both losses, the data selection, and two end-to-end
training runs with a tiny model, one of them interrupted and resumed.

### 2. Smoke test on any machine

```bash
docker run --rm -v $PWD/.cache:/cache $FINETUNE_IMAGE \
  --limit 400 --dev-images 80 --epochs 1 --batch-size 32 \
  --run-name smoke --output-dir /cache/runs --cache-dir /cache/work \
  --final-eval --eval-limit 60 --eval-cache /cache/emb
```

This trains on 320 images and evaluates on 60 per dataset. On four CPU cores it
takes about ten minutes; it only proves that every step works.

### 3. Train on Vertex AI

```bash
make finetune-push                          # needs: gcloud auth configure-docker us-central1-docker.pkg.dev
make finetune-submit RUN=textcaps-b32-r16   # prints the job spec, the console link and the log command
```

`finetune-submit` calls `python -m app.submit`, which sends a custom job with
one `n1-standard-8` and one Spot T4 to `us-central1`. Arguments after `--` go
to the trainer, for example:

```bash
cd src/model-finetune
python -m app.submit --image $FINETUNE_IMAGE --run-name textcaps-siglip-r16 \
  --wandb-key-file ~/secrets/wandb-key.txt \
  -- --config configs/textcaps_lora.yaml --model siglip-vit-b16 --batch-size 128 --wandb --final-eval
```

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
  --run-dir gs://glimpse-512102-data/runs/textcaps-b32-r16 --gains 0.5,0.75,1.0 --wandb
```

A gain of 1 is the fine-tuned model and 0 the pretrained one. Because the
update is added to the weights, values in between interpolate the two models
exactly, which trades TextCaps gains against any loss on COCO.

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
  the manifest and of the pack, the git commit and the image URI.
- Dependencies are pinned in `uv.lock`; `open_clip_torch` is pinned to the
  version `glimpse-eval` uses so both build identical models.
- The dev split, the batch order, the caption used for each image and the crop
  of each image are functions of `(seed, epoch, image id)`. Two runs see the
  same inputs in the same order.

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
configs/          default hyperparameters
scripts/          one-time data preparation
tests/            unit and end-to-end tests
```
