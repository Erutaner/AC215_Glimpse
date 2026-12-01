# MS4 live demo integration: verification record (2026-12-01)

Local stack started with `docker compose up --build -d` on macOS (Docker Desktop, 8 GB VM),
branch `douglas-ms4`. The search service loaded the MS3 bundle over public HTTPS:

```
{"severity": "INFO", "message": "loaded bundle https://storage.googleapis.com/glimpse-512102-data/indexes/ms3-siglip-b16-r64-30k: 30119 photos, model siglip-vit-b16 in 15.2s", "logger": "glimpse.search.api", "time": "2026-12-01T02:46:04.116Z", "event": "startup", "index_uri": "https://storage.googleapis.com/glimpse-512102-data/indexes/ms3-siglip-b16-r64-30k", "photos": 30119, "model": "siglip-vit-b16", "load_seconds": 15.18}
```

## Search through the frontend origin (nginx → search service)

```
$ curl -si -X POST localhost:3000/api/demo/search -H 'content-type: application/json' \
    -H 'X-Request-ID: demo-123' -d '{"query":"a book about CEOs sitting on a box","k":10}'
HTTP/1.1 200 OK
Server: nginx/1.27.5
Date: Tue, 01 Dec 2026 02:44:47 GMT
Content-Type: application/json
Content-Length: 3024
Connection: keep-alive
X-Request-ID: demo-123

{"query": "a book about CEOs sitting on a box", "k": 10, "model": "siglip-vit-b16", "index": "ms3-siglip-b16-r64-30k", "photos_searched": 30119, "took": {"encode_ms": 87.24, "search_ms": 0.627, "total_ms": 87.87}, "request_id": "demo-123"}
results (rank, score, source, image_id, caption):
   1 0.15174 textcaps_train  df80508657a52828 Multiple copy of the book titled "CEO Content Marketing and 
   2 0.11107 textcaps_val    de6c60548526861a A brochure printed on black paper stock welcomes Glass Explo
   3 0.10768 textcaps_train  3c0b123f7bb3ef84 A miscellaneous of items one being a manual for the BLOGer
   4 0.10607 textcaps_train  6b1176b55e386428 A metal box serves as the packaging for CCM Automatic Skates
   5 0.10553 textcaps_val    a3366a6b509bfa01 A science book is open on a desk in front of a laptop showin
   6 0.10458 textcaps_val    caef3d1e97c2cf15 A book about CEOs is sitting on top of a box.
   7 0.10412 textcaps_val    ff29aae56046bf2c Orozco El Embalsamador brand new in box and a Northwest DVD.
   8 0.10291 textcaps_val    0d6f54c1a331d990 A book called Make: techonology on your time sits on a table
   9 0.10233 textcaps_train  72838fb0a86b795f THREE PAPER BACK BOOKS WITH THE TOP ONE WRITTEN BY ERIC RIES
  10 0.10091 textcaps_train  0b6268699f9954de A magazine is open to a page with a picture of coffee crunch
```

The same id in both logs:

```
$ docker compose logs --no-log-prefix search-service | grep '"request_id": "demo-123"'
{"severity": "INFO", "message": "POST /v1/search 200 91.1ms", "logger": "glimpse.search.api", "time": "2026-12-01T02:44:43.308Z", "event": "request", "path": "/v1/search", "status": 200, "latency_ms": 91.11, "request_id": "demo-123", "httpRequest": {"requestMethod": "POST", "requestUrl": "http://localhost/v1/search", "status": 200, "latency": "0.0911s", "userAgent": "curl/8.16.0"}, "query": "a book about CEOs sitting on a box", "k": 10, "results": 10, "top_score": 0.1517, "encode_ms": 88.63, "search_ms": 0.567}
$ docker compose logs --no-log-prefix frontend | grep request_id=demo-123
```

## A failure, and finding it by its id

```
$ curl -si -X POST localhost:3000/api/demo/search -H 'content-type: application/json' \
    -H 'X-Request-ID: bad-k-1' -d '{"query":"a dog","k":0}'
HTTP/1.1 422 Unprocessable Entity
Content-Type: application/json
X-Request-ID: bad-k-1

{"detail":[{"type":"greater_than_equal","loc":["body","k"],"msg":"Input should be greater than or equal to 1","input":0,"ctx":{"ge":1}}]}

$ docker compose logs --no-log-prefix search-service | grep '"request_id": "bad-k-1"'
{"severity": "WARNING", "message": "POST /v1/search 422 0.3ms", "logger": "glimpse.search.api", "time": "2026-12-01T02:44:43.348Z", "event": "request", "path": "/v1/search", "status": 422, "latency_ms": 0.33, "request_id": "bad-k-1", "httpRequest": {"requestMethod": "POST", "requestUrl": "http://localhost/v1/search", "status": 422, "latency": "0.0003s", "userAgent": "curl/8.16.0"}}
```

With the search service stopped (`docker compose stop search-service`), nginx answers with JSON
and the id instead of an HTML 502:

```
HTTP/1.1 503 Service Temporarily Unavailable
Content-Type: application/json
X-Request-ID: down-1

{"detail":"search service unavailable (it may still be loading its index)","request_id":"down-1"}
```

Other checks: a request without `X-Request-ID` gets one from nginx (`X-Request-ID:
e88285277f01607daab7ed2472286a09`); `GET /api/demo/search` is refused (403);
`/api/v1/library` still reaches api-service (200).

## Feedback: one vote, read back

```
$ curl -si -X POST localhost:3000/api/demo/feedback -H 'content-type: application/json' -H 'X-Request-ID: vote-1' \
    -d '{"request_id":"demo-123","query":"a book about CEOs sitting on a box","image_id":"caef3d1e97c2cf15",
         "image_url":"https://storage.googleapis.com/glimpse-512102-data/datasets/textcaps/train_images/caef3d1e97c2cf15.jpg",
         "source":"textcaps_val","rank":6,"vote":"up"}'
HTTP/1.1 201 Created
X-Request-ID: vote-1

{"id":1,"created_at":"2026-12-01T02:44:57.110Z","request_id":"demo-123","query":"a book about CEOs sitting on a box","image_id":"caef3d1e97c2cf15","image_url":"https://storage.googleapis.com/glimpse-512102-data/datasets/textcaps/train_images/caef3d1e97c2cf15.jpg","source":"textcaps_val","rank":6,"vote":"up","index_name":"ms3-siglip-b16-r64-30k","collection_version":""}

$ docker compose logs --no-log-prefix search-service | grep '"event": "feedback"'
{"severity": "INFO", "message": "feedback up on caef3d1e97c2cf15 for request demo-123", "logger": "glimpse.search.api", "time": "2026-12-01T02:44:57.117Z", "event": "feedback", "feedback_id": 1, "vote": "up", "image_id": "caef3d1e97c2cf15", "rank": 6, "search_request_id": "demo-123", "query": "a book about CEOs sitting on a box", "index_name": "ms3-siglip-b16-r64-30k", "collection_version": ""}
```

An invalid vote (`"vote":"maybe"`) returns 422 and is not stored. After the service was stopped
and started again, the UI's votes below were saved as ids 2 and 3, so the SQLite file in the
`search_feedback` volume survives a restart. Read-back now:

```
$ curl -s 'localhost:3000/api/demo/feedback?limit=5'
{"count": 3, "totals": {"up": 2, "down": 1}}
{"id": 3, "created_at": "2026-12-01T02:49:34.136Z", "request_id": "3dab5fdc47c4e2cce2f9c15e15325503", "image_id": "de6c60548526861a", "rank": 2, "vote": "down", "index_name": "ms3-siglip-b16-r64-30k"}
{"id": 2, "created_at": "2026-12-01T02:49:34.083Z", "request_id": "3dab5fdc47c4e2cce2f9c15e15325503", "image_id": "df80508657a52828", "rank": 1, "vote": "up", "index_name": "ms3-siglip-b16-r64-30k"}
{"id": 1, "created_at": "2026-12-01T02:44:57.110Z", "request_id": "demo-123", "image_id": "caef3d1e97c2cf15", "rank": 6, "vote": "up", "index_name": "ms3-siglip-b16-r64-30k"}
```

## In the browser (Playwright, Chromium, 1440×1000)

The real UI at `http://localhost:3000/#/search?q=a%20book%20about%20CEOs%20sitting%20on%20a%20box&collection=demo`:
status line "10 results · 30,119 photos in collection · 284.15 ms service time"; *Useful* on
result 1 and *Not useful* on result 2 were saved; the request id under the results
(`3dab5fdc47c4e2cce2f9c15e15325503`) is the one in the search-service log entry and in both
feedback entries (`search_request_id`). A 501-character query shows
"422: query: String should have at most 500 characters" with its request id.

| Screenshot | What |
|---|---|
| [demo-search-live-results.png](../../../docs/screenshots/ms4/demo-search-live-results.png) | live results, collection size, vote buttons |
| [demo-search-live-vote.png](../../../docs/screenshots/ms4/demo-search-live-vote.png) | full page after two votes, request id at the bottom |
| [demo-search-error-request-id.png](../../../docs/screenshots/ms4/demo-search-error-request-id.png) | the error state with a readable 422 and its request id |

Not covered here: the Cloud Run deployment (unchanged; it still runs the MS3 image), the 312k
bundle in compose (documented, not started in this run), and phone layout.
