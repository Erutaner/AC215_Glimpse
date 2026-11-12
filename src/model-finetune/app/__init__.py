"""LoRA fine-tuning of the Glimpse retrieval model on TextCaps.

Modules:
    config    - one dataclass with every hyperparameter; YAML file plus CLI overrides
    lora      - low-rank adapters as weight parametrizations; inject, save, merge
    losses    - CLIP (softmax) and SigLIP (sigmoid) contrastive losses
    data      - manifests, the dev split, the resized training pack, the dataset
    pack      - build the resized training pack from the original images
    train     - the training loop: checkpoints, resume after preemption, W&B
    evaluate  - score the result with glimpse-eval on TextCaps and COCO
    submit    - send the job to Vertex AI (Spot T4 by default)
    storage   - small helpers for local and gs:// paths
    weights   - keep the pretrained weights in our bucket instead of downloading them every job

This file stays import-free so `python -m app.submit` runs with the standard
library only.
"""

__version__ = "0.1.0"
