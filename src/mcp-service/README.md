# mcp-service — your photo library as agent tools

A [Model Context Protocol](https://modelcontextprotocol.io/) server (streamable HTTP at
`/mcp`, stateless, JSON responses) that exposes the library to any MCP client: Claude
Desktop, an IDE, or an agent framework. It is a thin adapter over the API's
`POST /api/v1/tools/{name}` endpoint, so the tool logic exists exactly once.

| Tool | What it does |
|---|---|
| `library_overview()` | counts, date range, top places, cameras, collections |
| `search_photos(query, k, date_from, date_to, country, city, place, camera)` | CLIP visual search with metadata filters |
| `count_photos(concept, …filters, include_screenshots)` | counts by metadata, or by CLIP concept with confident / uncertain bands |
| `photo_stats(by, …filters)` | breakdown by year, month, country, city, camera, weekday, hour, tag |
| `get_photo(photo_id)` | full details of one photo |
| `list_collections()` | trips, events and albums |
| `list_photos(k, sort, collection_id, …filters)` | metadata-only listing |

## Connect a client

```json
{ "mcpServers": { "glimpse": { "type": "http", "url": "http://localhost:8080/mcp" } } }
```

Quick check:

```bash
curl -s localhost:8080/health
curl -s localhost:8080/mcp -H 'content-type: application/json' -H 'accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

## Tests

```bash
uv run pytest -q
```
