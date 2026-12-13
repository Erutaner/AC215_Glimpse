# MS5: model promotion to GKE and rollback — record

Recorded on 2026-12-13 (UTC, 23:31–23:50) against the public URL **http://34.29.170.208**
(cluster `glimpse`, `us-central1-a`), from branch `douglas-ms5`. The commands are the ones in
`src/ml-workflow` (`pipeline.py promote`), which run the pipeline's `promote-to-gke` step.
Full transcript of every command and its output: [`promotion-and-rollback.txt`](promotion-and-rollback.txt).

| Check | Result | Evidence |
|---|---|---|
| Start | cluster was stopped (0 nodes); `cluster.sh start` → both searches answered after 318 s; public check PASS on `ms4-siglip-b16-r64-312k`, 312,479 photos | transcript, `screenshots/served-312k-before.png` |
| Promote 312k → 30k | `pipeline.py promote ms3-siglip-b16-r64-30k` (run name → `gs://…/indexes/…` → public HTTPS URI): rollout done and the new pod reported `ms3-siglip-b16-r64-30k`, 30,119 photos, in 39 s | transcript |
| Public URL after promotion | `check_demo_search.py --expect-index ms3-siglip-b16-r64-30k`: PASS (3 ranked results, k=0 → 422); the page shows "30,119 photos in collection" | `screenshots/served-30k.png` |
| Rollback 30k → 312k | `pipeline.py promote --rollback`: pod reported `ms4-siglip-b16-r64-312k`, 312,479 photos, in 44 s; public check PASS with `--expect-index … --expect-count 312479` | transcript, `screenshots/served-312k-after-rollback.png` |
| Bundle that cannot be loaded | `promote …/indexes/does-not-exist --timeout 120`: the new pod never became ready; the step restored the 312k URI and the previous pod template and exited 1. **99 of 99** public searches sent once a second during the attempt answered 200 | transcript |
| After the failed attempt | `promote --status` and the public check: still `ms4-siglip-b16-r64-312k`, 312,479 photos | transcript |
| The step inside Vertex AI | a one-step pipeline with `promote-to-gke` (action `status`, changes nothing) ran on Vertex AI Pipelines as `glimpse-dev` and succeeded: from inside the pipeline it read the cluster, the ConfigMap and the serving pod (`ready_nodes: 1`, serving `ms4-siglip-b16-r64-312k`, 312,479 photos). Run `glimpse-promote-to-gke-check-20261213184107` | transcript, Vertex AI console |
| Stop | `cluster.sh stop` → 0 nodes (189 s) | transcript |

End state: configured and served bundle `ms4-siglip-b16-r64-312k` (as before), cluster stopped.

The step's own output in the Vertex AI run (Cloud Logging, 23:43:48Z):

```json
{
  "configured": "https://storage.googleapis.com/glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k",
  "previous": "https://storage.googleapis.com/glimpse-512102-data/indexes/ms3-siglip-b16-r64-30k",
  "ready_nodes": 1,
  "serving": {
    "index": "ms4-siglip-b16-r64-312k",
    "photos": 312479,
    "model": "siglip-vit-b16"
```

Not verified, and why:

- A full pipeline run that trains, passes the gate and promotes with `--deploy`: it takes
  hours of GPU time, and the gate may (correctly) reject the candidate. The pieces are
  covered separately: the gate (`tests/test_pipeline.py`), the place of `promote-to-gke`
  behind the gate and `--deploy` in the compiled graph (same file), the promotion itself on
  the live cluster (above), and the step running inside Vertex AI with the pipeline's
  identity (above).
- Start-then-stop of a stopped cluster by the step itself (`start_if_stopped`, used by the
  pipeline): tested against a stand-in API (`tests/test_promote_to_gke.py`), not on the
  real cluster; here the cluster was started with `cluster.sh start`.
- That the `GCP_SA_KEY` account used by `.github/workflows/retrain.yml` may submit
  Vertex AI pipeline runs.
