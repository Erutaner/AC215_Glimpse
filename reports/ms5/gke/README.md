# MS5: the app on GKE — verification record

Recorded on 2026-12-11 (UTC) against the public URL **http://34.29.170.208**, cluster `glimpse`
in `us-central1-a`, project `glimpse-512102`. Images `frontend:00e8958` and
`search-service:00e8958` were built from the merged MS4 commit `00e8958`; the manifests and
scripts are in `src/deployment/gke/` (how to use them: its README).

| Check | Result | Evidence |
|---|---|---|
| Public search through the frontend | 200; index `ms4-siglip-b16-r64-312k`, **312,479 photos searched**; text encoding about 140 ms, index search about 8 ms | `deployment-snapshot.txt`, `screenshots/demo-search-gke.png` |
| Invalid request | `k = 0` is rejected with 422 | `deployment-snapshot.txt` (smoke test line) |
| What runs | 1 node (e2-standard-4), `frontend` 1/1, `search-service` 1/1 using 2.1 GiB, feedback disk bound | `deployment-snapshot.txt` |
| Scaling | `frontend` 1 → 3 → 1 ready replicas; 37 of 37 public searches answered 200; the 30 sent at three replicas were proxied by all three pods (9 / 9 / 12) | `scale-frontend-1-3-1.log` |
| Rollout without downtime | both deployments replaced while 150 searches ran: 150 answered 200 | `rollout-no-downtime.log` |
| Change of index and rollback | 312k → 30k → back to 312k with `set_index.sh`; the pod reported 30,119 and then 312,479 photos | `index-switch-and-rollback.log` |
| Bundle that cannot be loaded | the switch timed out, the previous URI was restored, exit status 1; 200 of 200 searches answered 200 meanwhile | `index-switch-and-rollback.log` |
| Feedback persistence | one vote stored; still returned after the pod was replaced and after the node was removed and recreated | `stop-and-start.log` |
| Stop and start | stop: node count 0 in 193 s, URL not answering; start: first successful public search after 158 s, same URL | `stop-and-start.log` |

Not verified, and why:

- The personal-library views. That stack is not deployed on the cluster yet, so `/api/*`
  answers 502 and the sidebar shows "API offline". Only the indexed demo collection is live.
- That a pod cannot obtain the node's credentials. The cluster and node pool settings that
  provide this (`workloadPool`, `GKE_METADATA`) were read back; no request was made from
  inside a pod.
- A second node. Every check ran on one node.

The first rollout test, before the `preStop` delay was added to the pods, lost 2 of 150
requests at the moment the old pod stopped. With the delay: 0 of 150.
