# Sample run — evidence from one end-to-end execution

Everything here was produced by `tools/collect_sample_run.sh` against a running stack
(laptop with an RTX 4050; the VM run is identical minus the GPU).

| File | What it shows |
|---|---|
| `log-data-collector.txt` | trip planning, downloads, variants, upload to GCS, final summary |
| `collector-sample.md` | dataset rows in → library files out, with the EXIF actually written into a file |
| `log-data-processor.txt` | ingest batches, duplicate groups, events, the watch loop; data version per run |
| `processor-sample.md` | one file in → its Postgres row, its vector + metadata in ChromaDB, `ingest_runs` |
| `log-embed-service.txt` | model load (device, dim, aesthetic head) and requests |
| `embed-service-sample.md` | text and image → vectors |
| `log-api-service.txt`, `api-sample.md` | search (plain and planned), a counting question, the assistant, stats: request → response |
| `log-mcp-service.txt`, `mcp-sample.md` | `tools/list` and one tool call over MCP |
| `log-frontend.txt` | nginx |
| `deploy.log` | deployment of the same stack to the GCE VM |

Container health order on start-up (`docker compose ps`):
postgres, chromadb → embed-service → data-collector (exit 0) → data-processor (healthy
after the initial batch) → api-service → mcp-service, frontend.
