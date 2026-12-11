# Glimpse on Google Kubernetes Engine

The public app runs on a GKE cluster: **http://34.29.170.208**

The address is reserved, so it stays the same when the cluster is stopped and started again.
Direct link to the running example:
`http://34.29.170.208/#/search?q=a%20book%20about%20CEOs%20sitting%20on%20a%20box&collection=demo`

**The cluster is stopped when nobody needs it.** If the URL does not answer, start it
(see [Start and stop](#start-and-stop-the-cluster)); if you started it, stop it when you are done.

## What runs

```
Browser ──> load balancer 34.29.170.208:80 ──> frontend pods (nginx: UI + gateway)
                                                  │  /api/demo/search, /api/demo/feedback
                                                  ▼
                                              search-service pod ──> feedback disk (1 Gi)
                                              SigLIP text encoder + HNSW index
                                              (bundle downloaded from Cloud Storage at start-up)
```

| Kubernetes object | Kind | Notes |
|---|---|---|
| `frontend` | Deployment + LoadBalancer Service | stateless; this is the component to scale |
| `search-service` | Deployment (1 replica) + ClusterIP Service | loads the index bundle named in `search-index` |
| `search-feedback` | PersistentVolumeClaim, 1 Gi | SQLite file with the Useful / Not useful votes; survives pod restarts |
| `search-index` | ConfigMap, key `INDEX_URI` | which model + index is served; **not** part of the app manifests |
| `api-service` | Service without pods | placeholder so nginx starts; `/api/*` (personal library) answers 502 until that stack is deployed |

Currently served: `ms4-siglip-b16-r64-312k`, **312,479 photos**, HNSW efSearch = 2048.

Not on the cluster yet: the personal-library stack (api-service, embed-service, Postgres, ChromaDB,
data-processor). The UI's default "Personal library" view therefore shows an error; the
"Indexed demo collection" works. Link visitors to the demo-collection URL above.

## Names

| | |
|---|---|
| GCP project | `glimpse-512102` |
| Cluster / zone | `glimpse` / `us-central1-a` (Standard, 1 × e2-standard-4) |
| Namespace | `glimpse` |
| Deployments (container names) | `frontend` (`frontend`), `search-service` (`search-service`) |
| Images | `us-central1-docker.pkg.dev/glimpse-512102/glimpse/{frontend,search-service}:<tag>` |
| Image tag | short commit SHA the image was built from (now `00e8958`) |
| Public address | reserved regional address `glimpse-web` = `34.29.170.208` |
| Served index | ConfigMap `search-index`, key `INDEX_URI` |

All of these are variables in [`env.sh`](env.sh).

## One-time setup on your machine

1. Your Google account needs access to the project (ask Ji; role *Kubernetes Engine Admin*).
2. Install the gcloud CLI, then:

```bash
gcloud auth login
gcloud components install kubectl gke-gcloud-auth-plugin
src/deployment/gke/cluster.sh credentials     # writes the cluster into your kubeconfig
kubectl -n glimpse get pods                   # check
```

Starting, stopping and `status` only need gcloud, not kubectl.

## Start and stop the cluster

```bash
src/deployment/gke/cluster.sh status   # on or off, node count, does a search work
src/deployment/gke/cluster.sh start    # returns when a search works on the public URL
src/deployment/gke/cluster.sh stop     # node count to 0
```

- **Stop it when you are done.** Running costs about $0.17 per hour (one node and the load
  balancer); stopped it costs about $0.70 per day (load balancer, reserved address, disks).
- **Before stopping, ask in the team chat** whether someone else is using it.
- Stopping removes the node, not the cluster: deployments, the index setting and the feedback
  disk are kept. Starting brings everything back on the same URL without a new deploy.
- The cluster must be on for: the showcase (Dec 14), the final check before submission (Dec 15),
  and whenever someone tests a deploy, a model release or records the live demo.

## Deploy the application (manual rollout)

```bash
src/deployment/gke/build.sh            # Cloud Build: frontend + search-service, tag = short SHA of HEAD
src/deployment/gke/deploy.sh <tag>     # apply manifests with that tag, wait for readiness, smoke test
src/deployment/gke/smoke.sh            # the smoke test alone (optionally: smoke.sh <base URL>)
```

`deploy.sh` without a tag uses the tag written in [`k8s/kustomization.yaml`](k8s/kustomization.yaml).
What it does, in order:

1. `kubectl apply` of the namespace, and of the `search-index` ConfigMap **only if it does not exist**.
2. `kubectl apply` of the rendered manifests (`kubectl kustomize k8s`) with the image tag replaced.
3. `kubectl rollout status` for both deployments. The search service is replaced with
   `maxSurge: 1, maxUnavailable: 0`: the old pod answers until the new one has downloaded
   and loaded the index (about 30 s for 312k). Measured: 150 of 150 searches answered 200
   while both deployments were replaced.
4. Waits until replaced pods are gone, then runs `smoke.sh` on the public URL: `/health`,
   the page, one real search (3 results, photos searched), and an invalid `k` (must be 422).

Go back to the previous revision:

```bash
kubectl -n glimpse rollout history deployment/frontend
kubectl -n glimpse rollout undo deployment/frontend          # same for deployment/search-service
src/deployment/gke/deploy.sh <previous tag>                  # or redeploy a known tag
```

A commit SHA made only of digits and `e` (such as `00e8958`) is a number to YAML: keep the
quotes around `newTag` in `kustomization.yaml`.

## Change the served index (model release)

The model and the index are one bundle; the search service downloads the bundle named by
`INDEX_URI` when it starts. The value lives in the ConfigMap `search-index`, outside the
application manifests, so **an application deploy never changes which index is served**.

```bash
src/deployment/gke/set_index.sh                 # configured URI, previous URI, what the pod reports
src/deployment/gke/set_index.sh <INDEX_URI>     # switch; returns when the new bundle is serving
src/deployment/gke/set_index.sh --rollback      # back to the bundle served before the last switch
```

`<INDEX_URI>` is the public HTTPS form of a bundle folder, for example
`https://storage.googleapis.com/glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k`.
If the new bundle does not come up within `ROLLOUT_TIMEOUT` seconds (default 600), the script
restores the previous URI and exits with status 1; the old pod serves the whole time.
Both paths were exercised: see `reports/ms5/gke/index-switch-and-rollback.log`.

## Scale

```bash
kubectl -n glimpse scale deployment/frontend --replicas=3
kubectl -n glimpse get deployment frontend
kubectl -n glimpse scale deployment/frontend --replicas=1
```

`scale_demo.sh 3` runs this with public searches before, during and after and prints every
command and its output. The recorded run is `reports/ms5/gke/scale-frontend-1-3-1.log`:
1 → 3 → 1 ready replicas, 37 of 37 searches answered 200, and the 30 searches sent while
three replicas were ready were proxied by all three (9 / 9 / 12).

The replica count is not written in the manifest, so a deploy does not reset it.
The search service stays at one replica: it holds 2.1 GiB of index in memory and writes the
feedback file.

## Create the cluster from nothing

```bash
src/deployment/gke/cluster.sh create        # reserved address + cluster (about 8 minutes)
src/deployment/gke/cluster.sh credentials
src/deployment/gke/build.sh
src/deployment/gke/deploy.sh
```

If the address is new, put it in `k8s/frontend.yaml` (`loadBalancerIP`).

## Credentials, security, limits

- No secret is in the repository or in the cluster. The bundle is read from a public bucket
  over HTTPS, and the pods use no Google Cloud credentials.
- The nodes run as the project's `glimpse-dev` service account, which has the broad Editor
  role (the default compute service account has no roles in this project, and granting roles
  needs the project owner). Workload Identity is enabled on the cluster and the node pool
  (`GKE_METADATA`), which keeps pods from using the node's account. A dedicated node account
  with only `artifactregistry.reader` and `container.defaultNodeServiceAccount` is the cleaner
  setup and needs two commands from the owner.
- The site is served over plain HTTP (no domain, no certificate).
- One node: if it fails, the app is down until GKE replaces it.

## Files

| File | Purpose |
|---|---|
| `env.sh` | project, zone, cluster, namespace, registry, address |
| `cluster.sh` | create, start, stop, status, credentials, delete |
| `build.sh`, `cloudbuild.yaml` | build and push the images on Cloud Build |
| `deploy.sh` | apply the manifests with one image tag, wait, smoke test |
| `smoke.sh` | checks through the public URL |
| `set_index.sh` | show, switch or roll back the served index |
| `scale_demo.sh` | the recorded scaling demonstration |
| `k8s/` | the manifests (kustomize) |
