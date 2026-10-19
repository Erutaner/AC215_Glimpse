# model-training — experiments and evaluation

No model is trained in Milestone 2: zero-shot CLIP is the adapted baseline. This
container measures it, compares candidate models, and evaluates the deployed pipeline
against the ground truth the collector produced. Results are committed in
[`experiments/`](experiments) (`REPORT.md`, JSON, query sets) so they are reproducible
without re-running.

## What it measures

**Benchmarks** (`app/benchmark.py`) — text→image and image→text Recall@1/5/10 on COCO
Karpathy 5k and Flickr30k 1k for `ViT-B-32-quickgelu/openai` (deployed),
`ViT-L-14-quickgelu/openai` and `ViT-B-16-SigLIP/webli`, plus images/s. Published
zero-shot figures are listed next to ours.

**This library** (`app/library_eval.py`, ground truth = `data/eval/library_manifest.csv`):

| Feature | Metric |
|---|---|
| Search, caption-style queries (Unsplash descriptions, 150) | Recall@1/5/10, MRR, latency — planner off |
| Search, natural queries (100, written once by the LLM, cached in `experiments/queries_natural.json`) | same; the 40 time/place queries are run with the planner **off and on** to measure its value |
| Near-duplicate groups | pairwise precision / recall / F1 vs planted variants and copies; best-shot accuracy (original or burst frame chosen) |
| Trips & events | adjusted Rand index and purity vs the planted trips |
| Screenshot detection | precision / recall |
| Concept counting | precision / recall / F1 over 12 concepts at cosine thresholds 0.20–0.30 (ground truth from Unsplash keywords) → the thresholds used by the API |
| Assistant | accuracy on 11 questions whose answers are computed from the ground truth, plus latency |

## Run

```bash
# full (GPU recommended; ~10 min incl. dataset download on first run)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml --profile eval run --rm model-training
# quick: 100 benchmark images, no assistant
BENCH_LIMIT=100 RUN_CHAT=0 docker compose --profile eval run --rm model-training
```

| Variable | Default | Meaning |
|---|---|---|
| `RUN_BENCHMARK` / `RUN_LIBRARY` / `RUN_CHAT` | 1 | which parts to run |
| `BENCH_LIMIT` | | cap benchmark images (smoke test) |
| `API_BASE_URL`, `EMBED_SERVICE_URL`, `DATABASE_URL`, `CHROMA_*` | compose values | the running stack to evaluate |

## Next (MS3)

Fine-tuning CLIP on Vertex AI (COCO first for a reproducible run, then a few hundred
library photos with written captions), tracked in W&B, scored with exactly this harness.
The failure analysis in `REPORT.md` says which bucket to attack first (query phrasing,
private concepts, near-identical photos, or time/place — the last is a filter problem,
not a model problem).
