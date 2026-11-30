# Milestone 4 scale study: 30,119 → 312,479 photos

The search collection grew from the Milestone 3 bundle (30,119 photos) to **312,479 unique photos**,
embedded with the same checkpoint (SigLIP ViT-B/16, LoRA r64, merged; sha256 `2e5129c0…`). This folder
holds the measurements of what that growth does to the index.

| File | What it is |
|---|---|
| `scale_report.md` / `scale_report.json` | every number below, at four collection sizes |
| `collection.json` | the versioned collection manifest (sources, identity rule, duplicates, held-out provenance) |
| `import/*.report.json` | one report per imported COCO 2017 split (counts, skipped photos, timings) |
| `sweeps/m64_efc400.scale_report.*` | the same measurements with a denser graph (M=64, efConstruction=400) |

## Where the bundle is

```
gs://glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k/
```

It has the same files as the Milestone 3 bundle (`index.faiss`, `items.jsonl`, `text_encoder.pt`,
`embeddings.npy`, `bundle.json`), so the search service loads it by pointing `INDEX_URI` at it. Three
things are new:

- every line of `items.jsonl` has a `key` field, the photo's stable identity (see below);
- `collection.json` is the collection manifest, and `bundle.json` → `collection` names it and its version;
- `bundle.json` → `index.ef_search` is **2048** (Milestone 3: 128). The reason is in
  [What HNSW costs](#what-hnsw-costs-at-this-size).

The Milestone 3 bundle `indexes/ms3-siglip-b16-r64-30k/` is untouched.

## The collection

Version `0f0bb5b334362d7d` (the first 16 hex digits of the SHA-256 over the sorted photo keys, so the
version changes exactly when the set of photos changes).

| Source | Photos | Role |
|---|---|---|
| textcaps_train | 19,757 | gallery only |
| textcaps_dev | 2,196 | held-out queries (10,973 captions) |
| textcaps_val | 3,166 | held-out queries (15,808 captions) |
| coco_karpathy5k | 5,000 | held-out queries (25,010 captions) |
| coco2017_train2017 | 113,880 | gallery only |
| coco2017_unlabeled2017 | 123,403 | gallery only |
| coco2017_test2017 | 40,670 | gallery only |
| coco2017_val2017 | 4,407 | gallery only |
| **Total** | **312,479** | |

- **Stable IDs.** A photo's key is `<dataset family>:<image id>`, for example `coco:388974` or
  `textcaps:df80508657a52828`. All COCO sets share the family `coco` because they share one id space.
- **Duplicates.** The 5,000 Karpathy test photos come from COCO val2014, and COCO 2017 re-split the same
  photos: 4,407 of them sit in train2017 and 593 in val2017. The import skipped those 5,000 by key, so
  each exists once. At merge time a photo whose key is already present is not added; that check dropped
  0 photos, which confirms the import already left none.
- **Held-out provenance.** The three query sets are the Milestone 3 ones, unchanged. `collection.json` →
  `held_out` records each manifest's URI and SHA-256. None of the added photos has a caption in a query
  set, and the model was not retrained, so no held-out data reached training.
- **Images.** The new photos were never downloaded to a laptop. A cloud VM fetched the four COCO 2017
  archives (46 GB), wrote JPEG copies with a 384-pixel short side (the encoder's input is 224 pixels) to
  `gs://glimpse-512102-data/datasets/coco2017/s384/<split>/` (18 GB), and deleted the archives.
  282,360 photos imported, 0 failed.

## 30k and 312k side by side

Same process, same machine (Vertex AI `n1-standard-8`), same 51,791 held-out captions. Each smaller size
is a prefix of the full collection. Latency is the index alone (no text encoding): one query at a time,
one core, top 10, 500 queries.

| | 30,119 | 100,000 | 200,000 | 312,479 |
|---|---|---|---|---|
| HNSW build time | 7.2 s | 28.5 s | 66.3 s | 107.7 s |
| HNSW index size | 101 MB | 334 MB | 669 MB | 1,045 MB |
| Exact index size | 93 MB | 307 MB | 614 MB | 960 MB |
| Exact search, p50 / p95 | 7.8 / 8.7 ms | 27.3 / 29.5 ms | 54.2 / 58.3 ms | 83.3 / 88.7 ms |
| HNSW efSearch=128, p50 / p95 | 0.52 / 0.68 ms | 0.70 / 0.96 ms | 0.76 / 1.07 ms | 0.78 / 1.07 ms |
| HNSW efSearch=2048, p50 / p95 | 7.9 / 9.0 ms | 9.2 / 11.4 ms | 10.1 / 12.8 ms | 10.0 / 13.0 ms |
| HNSW efSearch=128, share of exact top 10 | 0.960 | 0.925 | 0.898 | 0.875 |
| HNSW efSearch=2048, share of exact top 10 | 0.998 | 0.992 | 0.985 | 0.976 |

Labelled Recall@5 (%): is the caption's own photo in the top 5 of the whole collection?

| Query set | Search | 30,119 | 100,000 | 200,000 | 312,479 |
|---|---|---|---|---|---|
| textcaps_dev | exact | 81.47 | 78.42 | 76.09 | 74.39 |
| | HNSW efSearch=128 | 78.01 | 68.95 | 62.71 | 58.77 |
| | HNSW efSearch=2048 | 81.41 | 77.45 | 74.25 | 70.96 |
| textcaps_val | exact | 77.58 | 74.01 | 71.92 | 70.33 |
| | HNSW efSearch=128 | 73.30 | 63.86 | 58.28 | 54.49 |
| | HNSW efSearch=2048 | 77.35 | 72.72 | 69.56 | 66.62 |
| coco_karpathy5k | exact | 70.58 | 40.69 | 31.82 | 27.07 |
| | HNSW efSearch=128 | 70.20 | 39.71 | 30.61 | 25.88 |
| | HNSW efSearch=2048 | 70.54 | 40.62 | 31.69 | 26.92 |

The 30,119 column reproduces the Milestone 3 numbers.

### Reading the table

Two different things lower Recall@5 as the collection grows, and the "exact" rows separate them.

1. **The task gets harder.** Exact search has no approximation, and it still drops: with ten times more
   photos there are more wrong photos that match a caption about as well as the right one. COCO queries
   fall the most (70.6 → 27.1) because the 282,360 added photos are COCO photos, the same kind of scene
   as the COCO queries. COCO captions describe a scene in general terms, so many of the new photos fit
   a caption equally well, and only the one it was written for counts as correct. TextCaps queries
   fall 7 points. This is not a worse model: the model and the query sets are identical in every
   column.
2. **The approximate index misses more.** This is the gap between an HNSW row and the exact row above
   it, covered next.

## What HNSW costs at this size

Exact search compares the query with every photo, so its latency grows in step with the collection:
7.8 ms → 83 ms. HNSW walks a graph and looks at a bounded number of photos, so its latency barely moves:
0.5 ms → 0.8 ms at efSearch=128.

The price is recall, and it depends on the kind of query. At 312,479 photos, with the Milestone 3
setting efSearch=128:

- COCO captions lose 1.2 points of Recall@5 (27.07 → 25.88);
- TextCaps captions lose 15.6 points (74.39 → 58.77 on dev; 70.33 → 54.49 on val).

At 30,119 the same setting cost TextCaps 3.5 points, so the loss grows with the collection. The single
agreement number (0.875 of the exact top 10, over a random mix of the three query sets) hides this
split between the two kinds of query, which is why the report measures labelled Recall through the
index for each query set.

efSearch is the number of candidates the search keeps while walking the graph. Raising it trades
latency for recall, without rebuilding anything:

| efSearch (312,479 photos, M=32) | 128 | 256 | 512 | 1024 | 2048 | 4096 | exact |
|---|---|---|---|---|---|---|---|
| Latency p50 (ms) | 0.78 | 1.41 | 2.44 | 4.61 | 9.97 | 23.3 | 83.3 |
| Share of exact top 10 | 0.875 | 0.916 | 0.945 | 0.964 | 0.976 | 0.984 | 1 |
| textcaps_dev Recall@5 | 58.77 | 63.14 | 66.47 | 69.01 | 70.96 | 72.05 | 74.39 |
| textcaps_val Recall@5 | 54.49 | 59.00 | 62.42 | 64.85 | 66.62 | 67.95 | 70.33 |
| coco_karpathy5k Recall@5 | 25.88 | 26.38 | 26.65 | 26.85 | 26.92 | 26.97 | 27.07 |

A denser graph (M=64, efConstruction=400; build 220 s instead of 108 s, index 1,125 MB instead of
1,045 MB) is better at every efSearch but does not close the gap either: textcaps_dev Recall@5 is 62.56
at efSearch=128, 72.60 at 2048 and 73.45 at 4096, against 74.39 exact.

**Setting shipped in the bundle: M=32, efSearch=2048.** It recovers 12 of the 16 lost points for about
10 ms per query, which is small next to the roughly 140 ms the text encoder takes on the service's two
CPUs. It is still 8 times faster than exact search at this size. The setting has to grow with the
collection: at 30,119 photos efSearch=512 is already within 0.7 points of exact in 1.9 ms, and
efSearch=2048 there is no faster than exact search (7.9 ms against 7.8 ms).

Not established: why TextCaps queries suffer so much more than COCO queries. The data show that they
do; the cause was not investigated.

## Embedding throughput

Each job downloads the photos from the bucket, decodes them and runs the image encoder; the rate
covers all three.

| Photos | GPU (Spot) | Images / s |
|---|---|---|
| Milestone 3 collection, original-size photos (30,119) | T4 | 45.9 |
| COCO 2017, 384-px copies, 5 shards (162,157) | T4 | 84.1 – 88.1 |
| COCO 2017, 384-px copies, 3 shards (120,203) | V100 | 109.2 – 112.2 |

The 282,360 new photos were split into 8 shards of at most 41,200 photos, one Vertex AI job per shard,
two running at a time (the project's quota is one Spot T4 and one Spot V100). All 8 succeeded on the
first attempt with 0 failed photos; none was preempted. A V100 is only about 1.3 times faster than a T4
here, so the rate is limited by download and decoding on the 8 CPUs rather than by the GPU. The smaller
copies nearly double the T4 rate compared with Milestone 3.

## Adding photos to an existing index

Measured at full size: an index of 302,479 photos, then the last 10,000 appended.

- **Appending is about 20 times faster than rebuilding**: 5.3 s (1,886 photos/s) against 107 s.
- **Quality is unchanged**: every appended photo is found as its own nearest neighbour, and the
  appended index agrees with exact search as well as a fresh build (0.978 against 0.976).
- **A retried batch corrupts the index unless it is checked.** Sending the same 10,000 photos again
  grows the index to 322,479 entries, and every one of those photos then appears twice in a top 10.
  faiss does not know photo identities; it stores whatever vectors it is given.
- **Checking the photo key first makes the retry harmless**: with the check, the replay adds 0 photos.
  This is why every item carries a `key`.

## Does the deployed service load it?

Run inside the search-service image that is deployed on Cloud Run
(`search-service@sha256:7823f53a…`), unchanged, pinned to 2 CPUs like the service, calling the same
functions a request goes through.

| | 30,119 bundle (efSearch=128) | 312,479 bundle, efSearch=128 | 312,479 bundle as shipped (efSearch=2048) |
|---|---|---|---|
| Load time (download included) | 16.6 s | 24.8 s | 51.6 s |
| Peak memory of the process | 1,582 MiB | 2,205 MiB | 2,185 MiB |
| Files left in `/tmp` | 109 MB | 1,124 MB | 1,124 MB |
| Text encoding, p50 | 143 ms | 136 ms | 142 ms |
| Index search, p50 / p95 | 1.0 / 1.3 ms | 1.1 / 1.4 ms | 12.3 / 15.5 ms |
| Own photo in top 1 / 5 / 10 (200 textcaps_val captions) | 64.0 / 80.5 / 84.0% | 44.0 / 58.0 / 61.5% | 57.0 / 72.0 / 76.5% |

The two 312,479 columns load the same files; the load time differs only because the 1.6 GB download
took longer in the second run.

One of the 200 captions shows the effect directly. For "A young boy cheers while wearing a Longhorns
t shirt." the right photo scores 0.173 and the next best photo 0.129. With efSearch=128 the service
did not return the right photo at all in its top 10; with efSearch=2048 it is first.

It loads without a code change. Two things to know before deploying it:

- **Memory.** On Cloud Run `/tmp` is held in memory, so the 1.1 GB of bundle files left there count
  against the limit together with the process: about 3.2 GiB of the configured 4 Gi. It fits with less
  than 1 GiB to spare. Raising the limit to 8 Gi, or deleting `index.faiss` from `/tmp` after loading,
  removes the risk.
- **Source filter.** `SearchIndex.query` handles a source filter by fetching `k × 8` results and
  discarding the ones from other sources. In a collection where one source is 1% of the photos, a
  filtered search can return fewer than `k` results. This follows from the code; it was not measured.

## Time and cost

| Step | Where | Wall time |
|---|---|---|
| Import 4 COCO 2017 archives → 384-px copies in the bucket | cloud VM (e2-standard-4) | 75 min |
| Embed 282,360 photos (8 shards, two at a time, while the import was still running) | Vertex AI Spot T4 + V100 | 58 job-minutes |
| Merge, build, measure at 4 sizes × 9 efSearch values, write the bundle | Vertex AI n1-standard-8 + T4 | 61 min |

All Vertex AI jobs of the study, pilots and reruns included, come to **$5.23 at on-demand prices** (140
GPU-minutes on a T4, 51 on a V100, 63 CPU-only minutes); they ran as Spot jobs, so the bill is lower.
Embedding the 282,360 photos is $1.68 of that. The VM and five image builds add less than $1. Storage
for the copies and the bundle is about 22 GB.

## Reproducing it

```bash
# the image the scale, sweep and growth measurements run in (search_service.scale inside Dockerfile.indexer)
gcloud builds submit src/search-service --region us-central1 \
    --config src/search-service/cloudbuild.yaml --substitutions _TAG=ms4-scale \
    --service-account projects/glimpse-512102/serviceAccounts/glimpse-dev@glimpse-512102.iam.gserviceaccount.com

# on a cloud VM with ~60 GB of disk: one COCO 2017 split -> 384-px copies + manifest in the bucket
python scripts/ms4/ingest_coco2017.py --split train2017 --work /mnt/work \
    --exclude gs://glimpse-512102-data/datasets/manifests/coco_karpathy5k_test.jsonl

# embed a split in shards, with the Milestone 3 batch image
python scripts/ms4/submit_scale_jobs.py parts --split train2017

# merge the shards into the 30k collection, measure, write the bundle
python scripts/ms4/submit_scale_jobs.py scale --name ms4-siglip-b16-r64-312k --ef-search-serve 2048

# other index settings on the finished bundle (report only)
python scripts/ms4/submit_scale_jobs.py sweep --bundle ms4-siglip-b16-r64-312k --name m64 \
    --m 64 --ef-construction 400

# load the bundle with the deployed service image
python scripts/ms4/submit_scale_jobs.py check --bundle ms4-siglip-b16-r64-312k
```

`scripts/ms4/run_scale_pipeline.sh` chains the embedding and scale steps unattended on the VM.
The bundle was built from this code before it was committed, so its `provenance.git_sha` reads
`6b585c9-ms4-scale-worktree`; the image digest next to it identifies the exact code that ran.

The measurement code is `src/search-service/search_service/scale.py`; its tests are
`src/search-service/tests/test_scale.py` (17 tests, no GPU or network needed).
