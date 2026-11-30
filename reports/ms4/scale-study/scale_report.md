# Scale study: ms4-siglip-b16-r64-312k

Hardware: n1-standard-8, 8 CPUs. HNSW M=32, efConstruction=200; the service searches with efSearch=2048. Latency is one query at a time on one core, top 10, 500 queries. Every size is a prefix of the same collection, measured in one process.

## Collection

312,479 unique photos, version `0f0bb5b334362d7d`. A photo is identified by `<dataset family>:<image id>`; a photo whose key is already present is not added (0 dropped in this build).

| Source | Photos | Role |
|---|---|---|
| textcaps_train | 19,757 | gallery only |
| textcaps_dev | 2,196 | held-out queries |
| textcaps_val | 3,166 | held-out queries |
| coco_karpathy5k | 5,000 | held-out queries |
| coco2017_val2017 | 4,407 | gallery only |
| coco2017_train2017 | 113,880 | gallery only |
| coco2017_unlabeled2017 | 123,403 | gallery only |
| coco2017_test2017 | 40,670 | gallery only |

## Embedding the photos

Image embedding ran once per bundle on a Vertex AI GPU job; the numbers are the ones each job recorded (download, decode and image encoder together).

| Bundle | Photos | GPU | Failed | Seconds | Images/s |
|---|---|---|---|---|---|
| ms3-siglip-b16-r64-30k | 30,119 | Tesla T4 | 0 | 656.81 | 45.9 |
| coco2017_val2017 | 4,407 | Tesla T4 | 0 | 50.03 | 88.1 |
| coco2017_train2017.part00 | 38,000 | Tesla T4 | 0 | 441.6 | 86.1 |
| coco2017_train2017.part01 | 38,000 | Tesla V100-SXM2-16GB | 0 | 348.1 | 109.2 |
| coco2017_train2017.part02 | 37,880 | Tesla T4 | 0 | 434.22 | 87.2 |
| coco2017_unlabeled2017.part00 | 41,200 | Tesla V100-SXM2-16GB | 0 | 370.92 | 111.1 |
| coco2017_unlabeled2017.part01 | 41,200 | Tesla T4 | 0 | 481.06 | 85.6 |
| coco2017_unlabeled2017.part02 | 41,003 | Tesla V100-SXM2-16GB | 0 | 365.49 | 112.2 |
| coco2017_test2017.part00 | 40,670 | Tesla T4 | 0 | 483.73 | 84.1 |

## Index

| Measure | 30,119 photos | 100,000 photos | 200,000 photos | 312,479 photos |
|---|---|---|---|---|
| HNSW build time (s) | 7.17 | 28.51 | 66.33 | 107.74 |
| HNSW index size | 101 MB | 334 MB | 669 MB | 1045 MB |
| Exact (flat) index size | 93 MB | 307 MB | 614 MB | 960 MB |
| Exact search latency p50 / p95 (ms) | 7.826 / 8.668 | 27.28 / 29.524 | 54.23 / 58.259 | 83.286 / 88.684 |
| HNSW efSearch=16: latency p50 / p95 (ms) | 0.141 / 0.202 | 0.195 / 0.305 | 0.19 / 0.277 | 0.203 / 0.302 |
| HNSW efSearch=32: latency p50 / p95 (ms) | 0.193 / 0.279 | 0.274 / 0.407 | 0.292 / 0.415 | 0.294 / 0.434 |
| HNSW efSearch=64: latency p50 / p95 (ms) | 0.303 / 0.397 | 0.423 / 0.571 | 0.467 / 0.672 | 0.467 / 0.643 |
| HNSW efSearch=128: latency p50 / p95 (ms) | 0.516 / 0.677 | 0.701 / 0.962 | 0.758 / 1.067 | 0.781 / 1.069 |
| HNSW efSearch=256: latency p50 / p95 (ms) | 0.947 / 1.181 | 1.202 / 1.62 | 1.352 / 1.93 | 1.406 / 2.021 |
| HNSW efSearch=512: latency p50 / p95 (ms) | 1.884 / 2.546 | 2.181 / 2.893 | 2.307 / 3.241 | 2.442 / 3.454 |
| HNSW efSearch=1024: latency p50 / p95 (ms) | 3.833 / 4.65 | 4.201 / 5.563 | 4.773 / 6.248 | 4.614 / 6.36 |
| HNSW efSearch=2048: latency p50 / p95 (ms) | 7.922 / 8.968 | 9.241 / 11.444 | 10.135 / 12.763 | 9.965 / 12.955 |
| HNSW efSearch=4096: latency p50 / p95 (ms) | 19.418 / 21.708 | 22.703 / 26.251 | 24.594 / 30.281 | 23.275 / 28.965 |
| HNSW efSearch=16: share of exact top 10 found | 0.7923 | 0.7043 | 0.6503 | 0.6246 |
| HNSW efSearch=32: share of exact top 10 found | 0.8729 | 0.8035 | 0.7619 | 0.7321 |
| HNSW efSearch=64: share of exact top 10 found | 0.9256 | 0.8787 | 0.8419 | 0.8154 |
| HNSW efSearch=128: share of exact top 10 found | 0.9596 | 0.9251 | 0.8976 | 0.8747 |
| HNSW efSearch=256: share of exact top 10 found | 0.9776 | 0.9546 | 0.9352 | 0.9156 |
| HNSW efSearch=512: share of exact top 10 found | 0.9902 | 0.9739 | 0.9601 | 0.9446 |
| HNSW efSearch=1024: share of exact top 10 found | 0.9959 | 0.9845 | 0.975 | 0.9641 |
| HNSW efSearch=2048: share of exact top 10 found | 0.9984 | 0.9916 | 0.9851 | 0.9758 |
| HNSW efSearch=4096: share of exact top 10 found | 0.9996 | 0.996 | 0.9907 | 0.9843 |

## Labelled retrieval: is the caption's own photo in the top 5?

Text-to-image Recall@5 (%) of the held-out captions against the whole collection. "Exact" shows what a larger collection costs by itself; the HNSW rows show what the approximate index costs on top of that.

| Measure | 30,119 photos | 100,000 photos | 200,000 photos | 312,479 photos |
|---|---|---|---|---|
| textcaps_dev (10,973 captions): exact | 81.47 | 78.42 | 76.09 | 74.39 |
| textcaps_dev: HNSW efSearch=16 | 62.55 | 49.4 | 42.54 | 38.76 |
| textcaps_dev: HNSW efSearch=32 | 69.5 | 57.3 | 50.91 | 46.2 |
| textcaps_dev: HNSW efSearch=64 | 74.86 | 63.95 | 57.5 | 52.92 |
| textcaps_dev: HNSW efSearch=128 | 78.01 | 68.95 | 62.71 | 58.77 |
| textcaps_dev: HNSW efSearch=256 | 79.96 | 72.71 | 67.18 | 63.14 |
| textcaps_dev: HNSW efSearch=512 | 80.81 | 75.28 | 70.43 | 66.47 |
| textcaps_dev: HNSW efSearch=1024 | 81.26 | 76.68 | 72.72 | 69.01 |
| textcaps_dev: HNSW efSearch=2048 | 81.41 | 77.45 | 74.25 | 70.96 |
| textcaps_dev: HNSW efSearch=4096 | 81.44 | 77.94 | 75.11 | 72.05 |
| textcaps_val (15,808 captions): exact | 77.58 | 74.01 | 71.92 | 70.33 |
| textcaps_val: HNSW efSearch=16 | 57.77 | 45.27 | 39.09 | 36.09 |
| textcaps_val: HNSW efSearch=32 | 64.58 | 52.73 | 46.5 | 43.06 |
| textcaps_val: HNSW efSearch=64 | 69.98 | 59.1 | 52.73 | 49.01 |
| textcaps_val: HNSW efSearch=128 | 73.3 | 63.86 | 58.28 | 54.49 |
| textcaps_val: HNSW efSearch=256 | 75.53 | 67.33 | 62.5 | 59.0 |
| textcaps_val: HNSW efSearch=512 | 76.61 | 70.14 | 65.75 | 62.42 |
| textcaps_val: HNSW efSearch=1024 | 77.13 | 71.75 | 68.03 | 64.85 |
| textcaps_val: HNSW efSearch=2048 | 77.35 | 72.72 | 69.56 | 66.62 |
| textcaps_val: HNSW efSearch=4096 | 77.44 | 73.39 | 70.54 | 67.95 |
| coco_karpathy5k (25,010 captions): exact | 70.58 | 40.69 | 31.82 | 27.07 |
| coco_karpathy5k: HNSW efSearch=16 | 66.31 | 35.32 | 26.65 | 22.2 |
| coco_karpathy5k: HNSW efSearch=32 | 68.74 | 37.52 | 28.54 | 23.95 |
| coco_karpathy5k: HNSW efSearch=64 | 69.8 | 38.79 | 29.72 | 25.1 |
| coco_karpathy5k: HNSW efSearch=128 | 70.2 | 39.71 | 30.61 | 25.88 |
| coco_karpathy5k: HNSW efSearch=256 | 70.42 | 40.15 | 31.12 | 26.38 |
| coco_karpathy5k: HNSW efSearch=512 | 70.51 | 40.4 | 31.42 | 26.65 |
| coco_karpathy5k: HNSW efSearch=1024 | 70.53 | 40.54 | 31.6 | 26.85 |
| coco_karpathy5k: HNSW efSearch=2048 | 70.54 | 40.62 | 31.69 | 26.92 |
| coco_karpathy5k: HNSW efSearch=4096 | 70.57 | 40.66 | 31.77 | 26.97 |

## Appending to an existing index

- Appending 10,000 photos to an index of 302,479 took 5.3 s (1885.7 photos/s); rebuilding everything takes 107.12 s.
- Appended photos found as their own nearest neighbour: 100.0%.
- Share of exact top 10 found after appending: 0.978 (a fresh build: 0.9758).
- The same batch sent again without a check grows the index to 322,479 entries instead of 312,479, and 100.0% of those photos come back twice in a top 10.
- With a check on the photo key before adding, the replay adds 0 photos.
