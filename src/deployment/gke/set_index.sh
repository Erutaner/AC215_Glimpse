#!/usr/bin/env bash
# Show or change the index bundle (model + index) the search service serves.
#
#   src/deployment/gke/set_index.sh                 # the configured URI and what the pod reports
#   src/deployment/gke/set_index.sh <INDEX_URI>     # switch to that bundle; returns when it is serving
#   src/deployment/gke/set_index.sh --rollback      # back to the bundle served before the last switch
#
# The old pod keeps answering while the new one loads. If the new bundle does not
# come up, the previous URI is restored and the command fails.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/env.sh"
k() { kubectl -n "$NAMESPACE" "$@"; }
value() { k get configmap search-index -o "jsonpath={.data.$1}"; }
write() {  # INDEX_URI PREVIOUS_INDEX_URI
  k create configmap search-index --from-literal=INDEX_URI="$1" --from-literal=PREVIOUS_INDEX_URI="$2" \
    --dry-run=client -o yaml | k apply -f - >/dev/null
}
serving() {
  k exec deploy/search-service -- python -c "
import json, urllib.request
i = json.load(urllib.request.urlopen('http://127.0.0.1:8080/v1/info'))['index']
print('serving: index=%s photos=%s ef_search=%s' % (i.get('name'), i.get('photos'), i.get('ef_search')))"
}

settle() {  # DEPLOYMENT: wait until its replaced pods are gone, so a check cannot be answered by an old one
  for _ in $(seq 1 45); do
    [ "$(k get pods -l "app=$1" --no-headers | wc -l | tr -d ' ')" =       "$(k get deployment "$1" -o jsonpath='{.status.replicas}')" ] && return 0
    sleep 2
  done
}

current="$(value INDEX_URI)"
previous="$(value PREVIOUS_INDEX_URI)"
case "${1:-}" in
  "") echo "configured: $current"; echo "previous:   $previous"; serving; exit 0 ;;
  --rollback) target="$previous"; [ -n "$target" ] || { echo "no previous index recorded" >&2; exit 1; } ;;
  *) target="$1" ;;
esac
[ "$target" != "$current" ] || { echo "already configured: $current"; serving; exit 0; }

echo "switching: $current -> $target"
write "$target" "$current"
k rollout restart deployment/search-service >/dev/null
if k rollout status deployment/search-service --timeout="${ROLLOUT_TIMEOUT:-600}s"; then
  settle search-service
  serving
else
  echo "the new bundle did not come up; restoring $current" >&2
  write "$current" "$previous"
  k rollout undo deployment/search-service >/dev/null
  k rollout status deployment/search-service --timeout=600s
  exit 1
fi
