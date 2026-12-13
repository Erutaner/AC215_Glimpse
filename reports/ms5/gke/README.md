# MS5: the app on GKE — verification record

Recorded on 2026-12-11 (UTC) against the public URL **http://34.29.170.208**, cluster `glimpse`
in `us-central1-a`, project `glimpse-512102`. All six images carry the tag `00e8958`, the
merged MS4 commit they were built from; the manifests and scripts are in `src/deployment/gke/`
(how to use them: its README).

| Check | Result | Evidence |
|---|---|---|
| Indexed demo collection, through the frontend | 200; index `ms4-siglip-b16-r64-312k`, **312,479 photos searched**; text encoding about 140 ms, index search about 8 ms | `deployment-snapshot.txt`, `screenshots/demo-search-gke.png` |
| Personal library, through the frontend | 937 photos (961 files) ingested on the cluster; search returns results with thumbnails | `deployment-snapshot.txt`, `screenshots/library-home-gke.png`, `screenshots/library-search-gke.png` |
| LLM features | smart search used the planner (`"used_llm": true`, "last winter" became a date range); the chat assistant answered through Gemini | `llm-features.txt` |
| Invalid request | `k = 0` is rejected with 422 | `deployment-snapshot.txt` (smoke test line) |
| What runs | 1 node (e2-standard-4), 7 deployments ready, 4 disks bound; about 3.4 GiB of memory in use | `deployment-snapshot.txt` |
| Scaling | `frontend` 1 → 3 → 1 ready replicas; 37 of 37 public searches answered 200; the 30 sent at three replicas were proxied by all three pods (8 / 11 / 11) | `scale-frontend-1-3-1.txt` |
| Rollout without downtime | frontend and search service replaced while 150 searches ran: 150 answered 200 | `rollout-no-downtime.txt` |
| Change of index and rollback | 312k → 30k → back to 312k with `set_index.sh`; the pod reported 30,119 and then 312,479 photos | `index-switch-and-rollback.txt` |
| Bundle that cannot be loaded | the switch timed out, the previous URI was restored, exit status 1; 200 of 200 searches answered 200 meanwhile | `index-switch-and-rollback.txt` |
| Persistence | the feedback vote, the 937 photos and their vectors were still there after the node was removed and recreated | `stop-and-start.txt` |
| Stop and start | stop: about 190 s, URL not answering; start: both searches answered after 310 s, same URL | `stop-and-start.txt` |

Not verified, and why:

- That a pod cannot obtain the node's credentials. The cluster and node pool settings that
  provide this (`workloadPool`, `GKE_METADATA`) were read back; no request was made from
  inside a pod.
- A second node. Every check ran on one node, and the library disk requires one node.
- `mcp-service` is not deployed.

The index-switch, rollout and failed-bundle runs were recorded when only the frontend and the
search service were on the cluster; the scaling, stop/start and snapshot files are from the
full application; `llm-features.txt` was recorded on 2026-12-12 after the Workload Identity
binding was created. The first rollout test, before the `preStop` delay was added to the pods,
lost 2 of 150 requests at the moment the old pod stopped. With the delay: 0 of 150.
