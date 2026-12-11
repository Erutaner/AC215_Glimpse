#!/usr/bin/env bash
# Create, start, stop and inspect the GKE cluster the public app runs on.
#
#   src/deployment/gke/cluster.sh status        # on or off, node count, do both searches answer
#   src/deployment/gke/cluster.sh start         # nodes back; returns when both searches work (about 5 min)
#   src/deployment/gke/cluster.sh stop          # nodes to 0: nothing runs, the nodes are no longer billed
#   src/deployment/gke/cluster.sh credentials   # point kubectl at the cluster
#   src/deployment/gke/cluster.sh create        # once: the reserved address and the cluster
#   src/deployment/gke/cluster.sh delete        # remove the cluster (the address stays reserved)
#
# Stopping keeps the cluster, its configuration and the disks; starting brings every
# deployment back without a new deploy, on the same URL.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/env.sh"

gke() { gcloud container clusters "$@" --project "$PROJECT" --zone "$ZONE"; }
address() { gcloud compute addresses describe "$ADDRESS_NAME" --project "$PROJECT" --region "$REGION" --format='value(address)'; }
node_count() {  # node VMs that are running (the cluster's own counter lags behind a resize)
  gcloud compute instances list --project "$PROJECT" --filter="name~^gke-$CLUSTER- AND status=RUNNING"     --format='value(name)' | wc -l | tr -d ' '
}
search_works() {   # the indexed demo collection answers (frontend -> search service)
  curl -fsS -m 30 -o /dev/null -X POST "$1/api/demo/search"     -H 'content-type: application/json' -d '{"query":"a dog on a beach","k":1}'
}
library_works() {  # the personal library answers (frontend -> API -> Postgres, ChromaDB, embed service)
  curl -fsS -m 30 -o /dev/null "$1/api/v1/library" &&
    curl -fsS -m 60 -o /dev/null -X POST "$1/api/v1/search"       -H 'content-type: application/json' -d '{"query":"a dog on a beach","k":1,"smart":false}'
}
state() { if "$1" "$2" 2>/dev/null; then echo OK; else echo "not answering"; fi; }

case "${1:-status}" in
  create)
    address >/dev/null 2>&1 || gcloud compute addresses create "$ADDRESS_NAME" --project "$PROJECT" --region "$REGION"
    # --workload-pool: pods get no access to the node's service account through the metadata server.
    gke create "$CLUSTER" --num-nodes "$NODES" --machine-type "$MACHINE_TYPE" \
      --disk-type pd-balanced --disk-size 50 \
      --service-account "$NODE_SA" --workload-pool "$PROJECT.svc.id.goog" \
      --release-channel regular --logging SYSTEM,WORKLOAD --monitoring SYSTEM \
      --no-enable-managed-prometheus --labels app=glimpse,milestone=ms5
    echo "public address: http://$(address)   (next: cluster.sh credentials, then deploy.sh)"
    ;;
  start)
    url="http://$(address)"
    gke resize "$CLUSTER" --node-pool default-pool --num-nodes "$NODES" --quiet
    echo "nodes requested: $NODES. Waiting until both searches work at $url (images are pulled and the index is loaded first) ..."
    for _ in $(seq 1 120); do
      if search_works "$url" 2>/dev/null && library_works "$url" 2>/dev/null; then echo "up: $url"; exit 0; fi
      sleep 10
    done
    echo "not fully up after 20 minutes: demo collection $(state search_works "$url"), personal library $(state library_works "$url")" >&2
    echo "see: kubectl -n $NAMESPACE get pods" >&2
    exit 1
    ;;
  stop)
    gke resize "$CLUSTER" --node-pool default-pool --num-nodes 0 --quiet
    echo "stopped: 0 nodes. http://$(address) does not answer until 'cluster.sh start'."
    ;;
  status)
    url="http://$(address)"
    echo "cluster: $CLUSTER ($ZONE)  status: $(gke describe "$CLUSTER" --format='value(status)')  nodes: $(node_count)"
    echo "url: $url  demo collection: $(state search_works "$url")  personal library: $(state library_works "$url")"
    kubectl -n "$NAMESPACE" get deployments 2>/dev/null || true
    ;;
  credentials)
    gke get-credentials "$CLUSTER"
    ;;
  delete)
    gke delete "$CLUSTER"
    ;;
  *)
    sed -n '2,12p' "$0"; exit 2
    ;;
esac
