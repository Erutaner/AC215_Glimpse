"""Evaluation framework for Glimpse text-to-image retrieval.

Modules:
    manifest  - the JSONL evaluation-set format and data fingerprints
    prepare   - converters for COCO and TextCaps, and the text-in-image slice
    models    - one encoder interface over CLIP, OpenCLIP and SigLIP
    metrics   - multi-positive retrieval ranks, Recall@K and MRR
    stats     - cluster bootstrap confidence intervals and paired tests
    leakage   - exact and near-duplicate checks between train and eval images
    cache     - embedding cache keyed to model and data version
    tracking  - Weights & Biases logging
    cli       - the `glimpse-eval` command
"""

__version__ = "0.1.0"
