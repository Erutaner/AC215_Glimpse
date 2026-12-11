#!/usr/bin/env bash
# Create, start, stop and inspect the GKE cluster the public app runs on.
#
#   src/deployment/gke/cluster.sh status        # on or off, node count, does the URL answer
#   src/deployment/gke/cluster.sh start         # nodes back; returns when a search works (about 3 min)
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
node_count() { local n; n="$(gke describe "$CLUSTER" --format='value(currentNodeCount)')"; echo "${n:-0}"; }
search_works() {
  curl -fsS -m 30 -o /dev/null -X POST "$1/api/demo/search" \
    -H 'content-type: application/json' -d '{"query":"a dog on a beach","k":1}'
}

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
    echo "nodes requested: $NODES. Waiting until a search works at $url (the search service loads its index first) ..."
    for _ in $(seq 1 90); do
      if search_works "$url" 2>/dev/null; then echo "up: $url"; exit 0; fi
      sleep 10
    done
    echo "still not answering after 15 minutes; see: kubectl -n $NAMESPACE get pods" >&2
    exit 1
    ;;
  stop)
    gke resize "$CLUSTER" --node-pool default-pool --num-nodes 0 --quiet
    echo "stopped: 0 nodes. http://$(address) does not answer until 'cluster.sh start'."
    ;;
  status)
    url="http://$(address)"
    echo "cluster: $CLUSTER ($ZONE)  status: $(gke describe "$CLUSTER" --format='value(status)')  nodes: $(node_count)"
    if search_works "$url" 2>/dev/null; then echo "url: $url  search: OK"; else echo "url: $url  search: not answering"; fi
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
