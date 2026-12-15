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
                                                 │
              /api/demo/*  (indexed demo)        │        /api/*  (personal library)
                     ┌───────────────────────────┴───────────────────────────┐
                     ▼                                                       ▼
              search-service                                           api-service
     SigLIP text encoder + HNSW index                      ┌───────────────┼───────────────┐
     bundle from Cloud Storage at start-up                 ▼               ▼               ▼
     feedback disk (1 Gi)                            embed-service      ChromaDB        Postgres
                                                     (CLIP ViT-B/32)    (vectors)       (metadata)
                                                           ▲               ▲               ▲
                                                           └────── data-processor ─────────┘
                                                             (init: data-collector fetches
                                                              the sample library into /data)
```

| Kubernetes object | Kind | Notes |
|---|---|---|
| `frontend` | Deployment + LoadBalancer Service | stateless; this is the component to scale |
| `search-service` | Deployment (1 replica) + Service | loads the index bundle named in `search-index` |
| `api-service` | Deployment + Service | personal-library API; its LLM features use Workload Identity (see "LLM features") |
| `embed-service` | Deployment + Service | CLIP encoders, weights inside the image (3.6 GB) |
| `data-processor` | Deployment (1 replica) | init containers wait for the dependencies and fetch the sample library; then it embeds every photo and watches for uploads |
| `postgres`, `chromadb` | Deployment + Service + disk (2 Gi each) | not reachable from outside the cluster |
| `glimpse-data` | PersistentVolumeClaim, 5 Gi | the library on disk (`/data`), shared by frontend, API, embed service and processor |
| `search-feedback` | PersistentVolumeClaim, 1 Gi | SQLite file with the Useful / Not useful votes |
| `search-index` | ConfigMap, key `INDEX_URI` | which model + index is served; **not** part of the app manifests |
| `postgres-credentials` | Secret | user and a random password, created by the first deploy |
| `postgres-init` | ConfigMap | the schema from `db/init/`, applied by deploy.sh |

Recorded in the deployed demo collection: `ms4-siglip-b16-r64-312k`, **312,479 photos**, HNSW
efSearch = 2048. The [deployment record](../../../reports/ms5/gke/README.md) shows 937 photos from 961 files in the personal library, including planted near-duplicates and screenshots.

Not on the cluster: `mcp-service` (tools for MCP clients; nothing a visitor uses).

## Names

| | |
|---|---|
| GCP project | `glimpse-512102` |
| Cluster / zone | `glimpse` / `us-central1-a` (Standard, 1 × e2-standard-4) |
| Namespace | `glimpse` |
| Deployments (container name = deployment name) | `frontend`, `search-service`, `api-service`, `embed-service`, `data-processor`, `postgres`, `chromadb` |
| Images | `us-central1-docker.pkg.dev/glimpse-512102/glimpse/<name>:<tag>` for `frontend`, `search-service`, `api-service`, `embed-service`, `data-processor`, `data-collector` |
| Image tag | short SHA of the application release (e.g. `9e2c6ee`) |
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
src/deployment/gke/cluster.sh status   # on or off, node count, do both searches answer
src/deployment/gke/cluster.sh start    # returns when both searches work on the public URL (about 5 min)
src/deployment/gke/cluster.sh stop     # node count to 0 (about 3 min)
```

- **Stop it when you are done.** Running costs about $0.17 per hour (one node and the load
  balancer); stopped it costs about $0.70 per day (load balancer, reserved address, disks).
- **Before stopping, ask in the team chat** whether someone else is using it.
- Stopping removes the node, not the cluster: deployments, settings and every disk (library,
  database, vectors, feedback) are kept. Starting brings everything back on the same URL
  without a new deploy. Measured with the full application: 310 s from `start` until both
  searches answered, with the 937 photos and the stored vote still there.
- The public URL requires a running node. Start it before a live demonstration or manual smoke test.

## Deploy the application (manual rollout)

```bash
TAG=$(git rev-parse --short=7 HEAD)
src/deployment/gke/build.sh "$TAG"    # build the six app images
src/deployment/gke/deploy.sh "$TAG"     # apply manifests with that tag, wait for readiness, smoke test
src/deployment/gke/smoke.sh            # the smoke test alone (optionally: smoke.sh <base URL>)
```

`deploy.sh` without a tag uses the tag written in [`k8s/kustomization.yaml`](k8s/kustomization.yaml).
What it does, in order:

1. `kubectl apply` of the namespace; creates the `search-index` ConfigMap and the
   `postgres-credentials` Secret **only if they do not exist**; refreshes `postgres-init` from `db/init/`.
2. `kubectl apply` of the rendered manifests (`kubectl kustomize k8s`) with the image tag replaced.
3. `kubectl rollout status` for every deployment. On a new cluster the data processor needs a
   few minutes for its first pass over the library. The search service is replaced with
   `maxSurge: 1, maxUnavailable: 0`: the old pod answers until the new one has downloaded
   and loaded the index (about 30 s for 312k). Measured: 150 of 150 searches answered 200
   while both deployments were replaced.
4. Waits until replaced pods are gone, then runs `smoke.sh` on the public URL: `/health`,
   the page, one demo-collection search (3 results, photos searched), an invalid `k` (must be
   422), and one personal-library search.

Go back to the previous revision:

```bash
kubectl -n glimpse rollout history deployment/frontend
kubectl -n glimpse rollout undo deployment/frontend          # same for deployment/search-service
src/deployment/gke/deploy.sh "${PREVIOUS_TAG:?Set PREVIOUS_TAG to a known release}"                  # or redeploy a known tag
```

A commit SHA made only of digits and `e` (such as `00e8958`) is a number to YAML: keep the
quotes around `newTag` in `kustomization.yaml`.

## Change the served index (model release)

The model and the index are one bundle; the search service downloads the bundle named by
`INDEX_URI` when it starts. The value lives in the ConfigMap `search-index`, outside the
application manifests, so **an application deploy never changes which index is served**.

```bash
src/deployment/gke/set_index.sh                 # configured URI, previous URI, what the pod reports
src/deployment/gke/set_index.sh "${INDEX_URI:?Set INDEX_URI to the approved bundle URL}"     # switch; returns when the new bundle is serving
src/deployment/gke/set_index.sh --rollback      # back to the bundle served before the last switch
```

`<INDEX_URI>` is the public HTTPS form of a bundle folder, for example
`https://storage.googleapis.com/glimpse-512102-data/indexes/ms4-siglip-b16-r64-312k`.
If the new bundle does not come up within `ROLLOUT_TIMEOUT` seconds (default 600), the script
restores the previous URI and exits with status 1; the old pod serves the whole time.
Both paths were exercised: see `reports/ms5/gke/index-switch-and-rollback.txt`.

**Automatic promotion.** The Vertex AI pipeline does the same switch itself when its gate
promotes a new model (`src/ml-workflow`, step `promote-to-gke`): same ConfigMap keys, same
wait, same restore on failure, and it starts and stops the cluster if it is off. By hand,
from `src/ml-workflow`: `uv run python pipeline.py promote <run-name|URI>`, `promote
--rollback`, `promote --status`. See the ml-workflow README, section "Promotion to GKE".

## LLM features

The query planner and the chat assistant call Gemini on Vertex AI. The API pod carries no
key file: its Kubernetes service account `api-service` is mapped to the Google service
account `glimpse-dev` through Workload Identity. The mapping needs one IAM binding that only a
project owner can create. **It is in place for this project** (created 2026-12-12); on a new
project or after renaming the namespace or the service account, run it again:

```bash
gcloud iam service-accounts add-iam-policy-binding \
  glimpse-dev@glimpse-512102.iam.gserviceaccount.com --project glimpse-512102 \
  --role roles/iam.workloadIdentityUser \
  --member "serviceAccount:glimpse-512102.svc.id.goog[glimpse/api-service]"
```

Then restart the API (`kubectl -n glimpse rollout restart deployment/api-service`, or stop
and start the cluster). Without the binding, smart search falls back to plain search
(`"used_llm": false`) and `POST /api/v1/chat` answers 500; everything else works.
Verified on the public URL: `reports/ms5/gke/llm-features.txt`.

## Scale

```bash
kubectl -n glimpse scale deployment/frontend --replicas=3
kubectl -n glimpse get deployment frontend
kubectl -n glimpse scale deployment/frontend --replicas=1
```

`scale_demo.sh 3` runs this with public searches before, during and after and prints every
command and its output. The recorded run is `reports/ms5/gke/scale-frontend-1-3-1.txt`:
1 → 3 → 1 ready replicas, 37 of 37 searches answered 200, and the 30 searches sent while
three replicas were ready were proxied by all three (8 / 11 / 11).

The replica count is not written in the manifest, so a deploy does not reset it.
The search service stays at one replica: it holds 2.1 GiB of index in memory and writes the
feedback file. The whole application requests about half of the node (2.1 of 3.9 CPUs,
7.0 of 13 GiB) and uses about 3.4 GiB of memory when idle.

## Create the cluster from nothing

```bash
src/deployment/gke/cluster.sh create        # reserved address + cluster (about 8 minutes)
src/deployment/gke/cluster.sh credentials
src/deployment/gke/build.sh
src/deployment/gke/deploy.sh
```

If the address is new, put it in `k8s/frontend.yaml` (`loadBalancerIP`).

## Credentials, security, limits

- The search service reads the public bundle over HTTPS. The database credentials live in
  a Kubernetes Secret. The API uses Workload Identity for Gemini. Keep local key files out of Git.
- The nodes run as the project's `glimpse-dev` service account, which has the broad Editor
  role (the default compute service account has no roles in this project, and granting roles
  needs the project owner). Workload Identity is enabled on the cluster and the node pool
  (`GKE_METADATA`), which keeps pods from using the node's account. A dedicated node account
  with only `artifactregistry.reader` and `container.defaultNodeServiceAccount` is the cleaner
  setup and needs two commands from the owner.
- The site is served over plain HTTP (no domain, no certificate).
- The site is public while the cluster is on: anyone with the URL can search, vote and upload
  photos into the personal library.
- One node, by design: the library disk (`glimpse-data`) is ReadWriteOnce, so every pod that
  mounts it (frontend, API, embed service, processor) must run on the same node. If the node
  fails, the app is down until GKE replaces it.

## Automating the rollout from GitHub Actions

The repository variables are set (Settings → Secrets and variables → Actions → Variables):
`GCP_PROJECT`, `GKE_CLUSTER`, `GKE_ZONE`, `GKE_NAMESPACE`, `IMAGE_REGISTRY`, `PUBLIC_URL`.

The deploy job needs one secret, the service-account key. **It is set** as the repository
secret `GCP_SA_KEY` (2026-12-12). The key is not in the repository; to replace it, the
repository owner runs, on a machine that has the key file:

```bash
gh secret set GCP_SA_KEY --repo Erutaner/AC215_Glimpse < /path/to/glimpse-sa.json
```

The [CI workflow](../../../.github/workflows/ci.yml) uses these authentication and deployment steps:

```yaml
- uses: google-github-actions/auth@v2
  with: { credentials_json: "${{ secrets.GCP_SA_KEY }}" }
- uses: google-github-actions/setup-gcloud@v2
  with: { install_components: "kubectl,gke-gcloud-auth-plugin" }
- run: src/deployment/gke/cluster.sh credentials
- run: src/deployment/gke/build.sh "${GITHUB_SHA::7}"
- run: src/deployment/gke/deploy.sh "${GITHUB_SHA::7}"      # ends with the smoke test on the public URL
```

The [release job](../../../reports/ms5/release/README.md) starts a stopped cluster
before the rollout and stops it afterward if the job started it. It checks the served
index before and after deployment. Model promotion runs separately through Vertex AI.

## Files

| File | Purpose |
|---|---|
| `env.sh` | project, zone, cluster, namespace, registry, address |
| `cluster.sh` | create, start, stop, status, credentials, delete |
| `build.sh`, `cloudbuild.yaml` | build and push the images on Cloud Build |
| `deploy.sh` | apply the manifests with one image tag, wait, smoke test |
| `smoke.sh` | checks through the public URL: page, demo collection, personal library |
| `set_index.sh` | show, switch or roll back the served index |
| `scale_demo.sh` | the recorded scaling demonstration |
| `k8s/` | the manifests (kustomize) |
