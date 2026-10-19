#!/usr/bin/env bash
# Collect evidence of a pipeline run into docs/sample-run/: container logs and a
# sample input -> output for every stage. Run while the stack is up.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/docs/sample-run"
A="http://localhost:8000/api/v1"
mkdir -p "$OUT"

log() { echo "==> $1"; }

log "container logs"
for c in data-collector data-processor embed-service api-service mcp-service frontend; do
  docker logs "glimpse-$c" 2>&1 | grep -vE "HTTP Request|GET /health" | tail -n 400 > "$OUT/log-$c.txt" || true
done

log "collector: input (dataset rows) -> output (library files + EXIF)"
{
  echo "# data-collector: sample input -> output"; echo
  echo "## Input: Unsplash Lite rows (photos.tsv000, first 3 usable columns)"; echo '```'
  head -c 1200 "$ROOT/data/cache/unsplash-lite/photos.tsv000" | cut -c1-300; echo; echo '```'
  echo "## Output: library files"; echo '```'
  (cd "$ROOT/data/raw/library" && find . -type f | sed 's#^\./##' | sort | head -12 && echo "... $(find . -type f | wc -l) files total"); echo '```'
  echo "## Output: EXIF written into one file"; echo '```'
  docker compose -f "$ROOT/docker-compose.yml" run --rm --no-deps -T data-collector python -c "
import piexif, glob
f = sorted(glob.glob('/data/raw/library/2*/**/*.jpg', recursive=True))[0]
e = piexif.load(f)
print(f)
for ifd in ('0th', 'Exif', 'GPS'):
    for k, v in e[ifd].items():
        name = piexif.TAGS[ifd][k]['name'] if k in piexif.TAGS[ifd] else k
        if name in ('Make','Model','DateTime','DateTimeOriginal','OffsetTimeOriginal','ExposureTime','FNumber','ISOSpeedRatings','FocalLength','LensModel','GPSLatitude','GPSLatitudeRef','GPSLongitude','GPSLongitudeRef','Artist'):
            print(f'{ifd:4s} {name:20s} {v}')
" 2>/dev/null; echo '```'
  echo "## Summary"; echo '```json'; cat "$ROOT/data/eval/collector_summary.json"; echo '```'
} > "$OUT/collector-sample.md"

log "processor: one file -> one photo row + vector"
{
  echo "# data-processor: sample input -> output"; echo
  echo "## Input: a file on the library volume"; echo '```'
  f=$(cd "$ROOT/data/raw/library" && find 2* -type f -name '*.jpg' | sort | head -1); echo "data/raw/library/$f"; echo '```'
  echo "## Output: the photo row (Postgres)"; echo '```'
  docker exec glimpse-postgres psql -U glimpse -d glimpse -x -c "SELECT id, rel_path, taken_at, taken_at_source, place, country, camera_make, camera_model, iso, f_number, exposure_time, focal_length, is_screenshot, sharpness, brightness, aesthetic, quality, phash, tags, tag_scores, dup_group_id, event_id, embedded_model FROM photos WHERE rel_path = '$f';" | head -40; echo '```'
  echo "## Output: the vector (ChromaDB, first 8 of 512 dims) and its metadata"; echo '```'
  docker exec glimpse-postgres psql -U glimpse -d glimpse -At -c "SELECT id FROM photos WHERE rel_path = '$f'" | head -1 > /tmp/pid.txt
  PID=$(cat /tmp/pid.txt)
  CID=$(curl -s localhost:8001/api/v2/tenants/default_tenant/databases/default_database/collections | python -c "import sys,json; print(json.load(sys.stdin)[0]['id'])")
  curl -s -X POST "localhost:8001/api/v2/tenants/default_tenant/databases/default_database/collections/$CID/get" -H 'content-type: application/json' -d "{\"ids\":[\"$PID\"],\"include\":[\"embeddings\",\"metadatas\"]}" | python -c "import sys,json; d=json.load(sys.stdin); print('id', d['ids'][0]); print('embedding[:8]', [round(x,4) for x in d['embeddings'][0][:8]]); print('metadata', d['metadatas'][0])"; echo '```'
  echo "## Output: ingest runs (evidence of data version + model)"; echo '```'
  docker exec glimpse-postgres psql -U glimpse -d glimpse -c "SELECT id, started_at, finished_at, mode, n_scanned, n_new, n_aliases, n_failed, embed_model, data_version FROM ingest_runs ORDER BY id DESC LIMIT 5;"; echo '```'
  echo "## Output: library totals"; echo '```'
  docker exec glimpse-postgres psql -U glimpse -d glimpse -c "SELECT (SELECT count(*) FROM photos) AS photos, (SELECT count(*) FROM photo_aliases) AS exact_copies, (SELECT count(*) FROM photos WHERE is_screenshot) AS screenshots, (SELECT count(*) FROM dup_groups) AS dup_groups, (SELECT count(*) FROM collections WHERE kind='auto') AS auto_collections;"; echo '```'
} > "$OUT/processor-sample.md"

log "embed-service: text and image -> vectors"
{
  echo "# embed-service: sample input -> output"; echo
  echo '```'; echo 'POST /embed/text {"texts": ["a dog on a beach"]}'; curl -s localhost:8100/embed/text -H 'content-type: application/json' -d '{"texts":["a dog on a beach"]}' | python -c "import sys,json; d=json.load(sys.stdin); print(json.dumps({**d, 'embeddings': [[round(x,4) for x in d['embeddings'][0][:8]] + ['…']]}, indent=1))"; echo '```'
  echo '```'; echo "POST /embed/image {\"paths\": [\"raw/library/$f\"]}"; curl -s localhost:8100/embed/image -H 'content-type: application/json' -d "{\"paths\":[\"raw/library/$f\"]}" | python -c "import sys,json; d=json.load(sys.stdin); it=d['items'][0]; print(json.dumps({'model': d['model'], 'device': d['device'], 'took_ms': d['took_ms'], 'items': [{'name': it['name'], 'aesthetic': it['aesthetic'], 'embedding': [round(x,4) for x in it['embedding'][:8]] + ['…']}]}, indent=1))"; echo '```'
} > "$OUT/embed-service-sample.md"

log "api-service: search / query / chat"
{
  echo "# api-service: sample requests -> responses"; echo
  for body in '{"query":"a dog on a beach","k":3}' '{"query":"snowy mountains in Iceland last summer","k":3}'; do
    echo "## POST /api/v1/search $body"; echo '```json'; curl -s "$A/search" -H 'content-type: application/json' -d "$body" | python -c "
import sys,json; d=json.load(sys.stdin)
for r in d['results']: r['photo']={k:r['photo'][k] for k in ('id','taken_at','place','camera','tags','thumb_url')}
print(json.dumps(d, indent=1)[:4000])"; echo '```'; echo
  done
  echo '## POST /api/v1/query {"question":"How many photos of dogs did I take in 2025?"}'; echo '```json'
  curl -s "$A/query" -H 'content-type: application/json' -d '{"question":"How many photos of dogs did I take in 2025?"}' | python -c "
import sys,json; d=json.load(sys.stdin); d['photos']=[{'id':p['photo']['id'],'place':p['photo']['place']} for p in d['photos'][:5]]; print(json.dumps(d, indent=1)[:3000])"; echo '```'; echo
  echo '## POST /api/v1/chat {"message":"What did I do on my Japan trip? Show me a couple of highlights."}'; echo '```json'
  curl -s -m 240 "$A/chat" -H 'content-type: application/json' -d '{"message":"What did I do on my Japan trip? Show me a couple of highlights."}' | python -c "
import sys,json; d=json.load(sys.stdin); d['photos']=[{'id':p['id'],'place':p['place'],'taken_at':p['taken_at']} for p in d['photos']]; print(json.dumps(d, indent=1)[:5000])"; echo '```'; echo
  echo '## GET /api/v1/stats?by=country'; echo '```json'; curl -s "$A/stats?by=country&limit=6" | python -m json.tool; echo '```'
} > "$OUT/api-sample.md"

log "mcp-service: tools/list"
{
  echo "# mcp-service: tools/list and one tool call"; echo; echo '```json'
  curl -s localhost:8080/mcp -H 'content-type: application/json' -H 'accept: application/json, text/event-stream' -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | python -c "import sys,json; d=json.load(sys.stdin); print(json.dumps([{'name':t['name'],'description':t['description'][:90]} for t in d['result']['tools']], indent=1))"
  echo '```'; echo '```json'
  curl -s localhost:8080/mcp -H 'content-type: application/json' -H 'accept: application/json, text/event-stream' -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"count_photos","arguments":{"country":"Japan"}}}' | python -c "import sys,json; print(json.dumps(json.load(sys.stdin), indent=1)[:1200])"
  echo '```'
} > "$OUT/mcp-sample.md"

log "done: $OUT"
ls -la "$OUT"
