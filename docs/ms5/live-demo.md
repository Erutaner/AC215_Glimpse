# MS5 live demo: script and QR codes

Public app: **http://34.29.170.208** (GKE, reserved address; see `src/deployment/gke/README.md`).

| QR code | Opens |
|---|---|
| ![QR code: the example search](glimpse-live-qr.png) | The indexed demo collection, already searching *a book about CEOs sitting on a box* |
| ![QR code: the home page](glimpse-home-qr.png) | The home page |

The codes were checked by decoding them back to the URLs above. Plain HTTP: some phones
show a "not secure" note before opening the page; that is expected.

To make them again (for example if the address changes):

```bash
uvx --with segno python -c "import segno; segno.make('http://34.29.170.208/#/search?q=a%20book%20about%20CEOs%20sitting%20on%20a%20box&collection=demo', error='m').save('docs/ms5/glimpse-live-qr.png', scale=12, border=4)"
```

## Before the demo (15 minutes ahead)

The cluster is kept stopped. Tell the team chat you are starting it, then:

```bash
src/deployment/gke/cluster.sh start      # about 5 minutes; returns when both searches answer
src/deployment/gke/smoke.sh              # OK demo collection ... / OK personal library ...
(cd src/ml-workflow && uv run python pipeline.py promote --status)   # which model/index is served
```

Open the link from the QR code on your own phone once to warm it up.

## The demo (about 3 minutes)

1. **Scan the QR code.** The demo collection opens on *a book about CEOs sitting on a box*:
   the photo search runs over the indexed collection (312,479 photos) with the
   fine-tuned SigLIP model. Point out the timing line (text encoding ~140 ms, index
   search ~8 ms) and the request ID.
2. **Text in photos is the point of the fine-tune.** Try a query that depends on written
   text, then a plain scene query. Rehearse the queries first and keep the ones with good
   top results, for example:
   - `a red stop sign at an intersection`
   - `a bottle of wine with a label`
   - `a dog on a beach`
3. **Feedback.** Mark one result *Useful*: votes are stored on a disk that survives a
   cluster stop and start.
4. **Personal library.** Switch to the library: 937 photos ingested on the cluster, smart
   search turns "last winter" into a date range (Gemini planner).
5. **How a new model gets here (one slide or terminal).** A change to
   `src/ml-workflow/training_inputs.json` on `main` starts the Vertex AI pipeline
   (`.github/workflows/retrain.yml`). Fine-tune → evaluate → gate. Only a model that beats
   production on TextCaps without losing COCO builds a new index, and the
   `promote-to-gke` step switches the search service to it, checks the pod serves it, and
   rolls back on its own if not. Show `reports/ms5/promotion/` (switch and rollback on this
   URL) and `pipeline.py promote --status`.
6. **Scaling and rollout (if asked).** `kubectl -n glimpse scale deployment/frontend --replicas=3`
   and the records in `reports/ms5/gke/` (1 → 3 → 1 replicas, 150 of 150 searches during a rollout).

## If something goes wrong

| Symptom | Do |
|---|---|
| Page does not load | `src/deployment/gke/cluster.sh status`; if 0 nodes, `cluster.sh start` |
| Demo search errors but the page loads | `kubectl -n glimpse get pods`; `kubectl -n glimpse rollout restart deployment/search-service` (old pod serves until the new one is ready) |
| Wrong index served | `cd src/ml-workflow && uv run python pipeline.py promote --rollback` |
| Phone cannot reach it | Use a laptop browser; some guest Wi-Fi blocks plain HTTP to raw IPs |

## After the demo

Ask in the team chat whether anyone still needs the cluster, then `src/deployment/gke/cluster.sh stop`
(running costs about $0.17 per hour).
