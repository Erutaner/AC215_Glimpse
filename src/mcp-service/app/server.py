"""Glimpse MCP server.

Exposes the photo library as Model Context Protocol tools so any MCP client
(Claude Desktop, an agent framework, an IDE) can search, count and inspect
the user's photos. The server is a thin adapter: every tool is forwarded to
the API service's generic tool endpoint, so the logic lives in one place.

Transport: streamable HTTP at /mcp (stateless, JSON responses), mounted in a
small Starlette app that also serves /health for Docker.
"""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
import uvicorn
from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("glimpse.mcp")

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
PORT = int(os.environ.get("PORT", "8080"))

mcp = MCPServer(
    "glimpse",
    instructions="Tools over one person's photo library. Start with library_overview, then search_photos / count_photos / photo_stats. Photo ids returned by one tool can be passed to get_photo.",
)
http = httpx.Client(base_url=API_BASE_URL, timeout=120.0)


def _call(name: str, **args: Any) -> str:
    clean = {k: v for k, v in args.items() if v not in (None, "", [])}
    r = http.post(f"/api/v1/tools/{name}", json=clean)
    r.raise_for_status()
    body = r.json()
    return json.dumps(body["result"], default=str)


@mcp.tool()
def library_overview() -> str:
    """Overview of the photo library: counts, date range, top places, cameras, collections. Call first for orientation."""
    return _call("library_overview")


@mcp.tool()
def search_photos(query: str, k: int = 8, date_from: str = "", date_to: str = "", country: str = "", city: str = "",
                  place: str = "", camera: str = "") -> str:
    """Find photos by describing what they show (CLIP visual search), optionally restricted by date (ISO, date_to exclusive), place or camera."""
    return _call("search_photos", query=query, k=k, date_from=date_from, date_to=date_to, country=country, city=city, place=place, camera=camera)


@mcp.tool()
def count_photos(concept: str = "", date_from: str = "", date_to: str = "", country: str = "", city: str = "",
                 place: str = "", camera: str = "", include_screenshots: bool = False) -> str:
    """Count photos. With `concept` (e.g. 'a dog') counts photos showing it via CLIP and reports confident vs uncertain matches; without it counts by metadata only."""
    return _call("count_photos", concept=concept, date_from=date_from, date_to=date_to, country=country, city=city,
                 place=place, camera=camera, include_screenshots=include_screenshots)


@mcp.tool()
def photo_stats(by: str = "year", date_from: str = "", date_to: str = "", country: str = "", city: str = "") -> str:
    """Counts per group. `by` is one of: year, month, month_of_year, country, city, camera, weekday, hour, tag."""
    return _call("photo_stats", by=by, date_from=date_from, date_to=date_to, country=country, city=city)


@mcp.tool()
def get_photo(photo_id: str) -> str:
    """Full details of one photo: date, place, camera settings, detected concepts, duplicate group, collections."""
    return _call("get_photo", photo_id=photo_id)


@mcp.tool()
def list_collections() -> str:
    """Collections: automatic trips/events and the user's own albums, with counts and date ranges."""
    return _call("list_collections")


@mcp.tool()
def list_photos(k: int = 12, sort: str = "newest", collection_id: str = "", date_from: str = "", date_to: str = "",
                country: str = "", city: str = "", place: str = "", camera: str = "") -> str:
    """List photos by metadata only (no visual content), e.g. everything from a trip or a month."""
    return _call("list_photos", k=k, sort=sort, collection_id=collection_id, date_from=date_from, date_to=date_to,
                 country=country, city=city, place=place, camera=camera)


async def health(_: Request) -> JSONResponse:
    try:
        r = http.get("/health", timeout=5.0)
        api_ok = r.status_code == 200
    except httpx.HTTPError:
        api_ok = False
    return JSONResponse({"status": "ok" if api_ok else "degraded", "api": API_BASE_URL, "api_reachable": api_ok})


@asynccontextmanager
async def lifespan(_: Starlette):
    async with mcp.session_manager.run():
        yield


def build_app() -> Starlette:
    mcp_app = mcp.streamable_http_app(json_response=True, stateless_http=True, streamable_http_path="/mcp")
    return Starlette(routes=[Route("/health", health), Mount("/", app=mcp_app)], lifespan=lifespan)


app = build_app()

if __name__ == "__main__":
    log.info("Glimpse MCP server on :%d (tools at /mcp), forwarding to %s", PORT, API_BASE_URL)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")
