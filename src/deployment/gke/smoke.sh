#!/usr/bin/env bash
# Smoke test of the hosted app through its public URL: the UI is served, one real
# search returns results, and an invalid request is rejected.
#
#   src/deployment/gke/smoke.sh                        # this deployment's reserved address
#   src/deployment/gke/smoke.sh http://localhost:3000  # any base URL
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
. "$HERE/env.sh"
BASE="${1:-http://$(gcloud compute addresses describe "$ADDRESS_NAME" --project "$PROJECT" --region "$REGION" --format='value(address)')}"
QUERY="${QUERY:-a book about CEOs sitting on a box}"
body="$(mktemp)"; trap 'rm -f "$body"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

code="$(curl -sS -m 10 -o "$body" -w '%{http_code}' "$BASE/health")"
[ "$code" = 200 ] || fail "GET /health -> $code"
code="$(curl -sS -m 10 -o "$body" -w '%{http_code}' "$BASE/")"
[ "$code" = 200 ] && grep -qi "<title" "$body" || fail "GET / -> $code (no page)"

code="$(curl -sS -m 60 -o "$body" -w '%{http_code}' -X POST "$BASE/api/demo/search" \
  -H 'content-type: application/json' -d "{\"query\":\"$QUERY\",\"k\":3}")"
[ "$code" = 200 ] || fail "POST /api/demo/search -> $code: $(head -c 300 "$body")"
results="$(grep -o '"rank":' "$body" | wc -l | tr -d ' ')"
photos="$(sed -n 's/.*"photos_searched":\([0-9]*\).*/\1/p' "$body")"
index="$(sed -n 's/.*"index":"\([^"]*\)".*/\1/p' "$body")"
[ "$results" = 3 ] || fail "expected 3 results, got $results"
[ -n "$photos" ] || fail "no photos_searched in the response"

code="$(curl -sS -m 30 -o "$body" -w '%{http_code}' -X POST "$BASE/api/demo/search" \
  -H 'content-type: application/json' -d '{"query":"x","k":0}')"
[ "$code" = 422 ] || fail "k=0 should be rejected with 422, got $code"

echo "OK $BASE  index=$index  photos_searched=$photos  results=$results  invalid k -> 422"
