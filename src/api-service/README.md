# api-service — the Glimpse API

FastAPI application behind everything the web app and the MCP server do.
OpenAPI docs at http://localhost:8000/docs.

## Endpoints (prefix `/api/v1`)

| Area | Endpoints |
|---|---|
| Library | `GET /library`, `/library/overview`, `/ingest/status` |
| Photos | `GET /photos` (filters: year, month, country, city, place, camera, dates, collection, favorites, screenshots, deleted; sort newest/oldest/quality/random), `GET /photos/{id}`, `/photos/{id}/similar`, `/thumb`, `/display`, `POST /photos/upload`, `DELETE /photos/{id}`, `POST /photos/{id}/restore` |
| Search | `POST /search` (natural language → planner → CLIP), `POST /search/image` (by example) |
| Questions | `POST /query` (count / list / stats with a transparent plan), `POST /chat`, `GET /chat/{session}` |
| Stats | `GET /stats?by=year|month|month_of_year|country|city|camera|weekday|hour|tag` |
| Cleanup | `GET /duplicates`, `POST /duplicates/{id}/resolve` |
| Collections | `GET/POST /collections`, `GET/PATCH/DELETE /collections/{id}`, `POST /collections/{id}/photos`, `DELETE /collections/{id}/photos/{pid}` |
| Favorites | `PUT/DELETE /favorites/{id}` |
| Tools | `GET /tools`, `POST /tools/{name}` — the registry the assistant and the MCP server share |

`/health` reports database, vector count, embedding model and LLM provider.

## Layout

```
app/
  main.py          lifespan: DB pool, embed client, Chroma, concept index, LLM
  routers.py       all routes (thin)
  db.py            connection pool, PhotoFilter (SQL + Chroma `where`), queries
  schemas.py       Pydantic models (no GPS anywhere)
  clients.py       embed-service + ChromaDB clients, concept index
  llm/             provider-agnostic LLM: gemini (default), anthropic_, openai_compat
  services/
    search.py      vector search, filter relaxation, similar, by-image
    planner.py     regex gate + structured-output query plan
    query.py       complex queries (count with confident/uncertain bands, stats, list)
    tools.py       library tools (search, count, stats, get, list) + images for the assistant
    chat.py        tool-using conversation with [photo:ID] citations, sessions in Postgres
    stats.py       GROUP BY breakdowns
    library.py     summary, uploads, duplicates, collections, favorites
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL`, `CHROMA_HOST/PORT/COLLECTION`, `EMBED_SERVICE_URL` | compose values | stores and the embedding service |
| `LLM_PROVIDER` | gemini | `gemini` (Vertex AI, uses GCP credentials), `anthropic` (`ANTHROPIC_API_KEY`, default model `claude-opus-5-5`, with server-side refusal fallbacks enabled), `openai_compat` (`OPENAI_COMPAT_BASE_URL/MODEL`, e.g. vLLM) |
| `GEMINI_LOCATION` / `GEMINI_MODEL` / `GEMINI_FAST_MODEL` | global / gemini-3.8-flash / gemini-2.5-flash | assistant model and the fast planner model |
| `DATA_DIR` | /data | thumbnails, display images, upload inbox |

Without any LLM credentials the API still serves search, stats, duplicates and
collections; the planner falls back to plain CLIP search and the assistant says it is
not configured.

## Tests

```bash
uv run pytest -q     # filters → SQL/Chroma, serializers, planner gate, citations
```
