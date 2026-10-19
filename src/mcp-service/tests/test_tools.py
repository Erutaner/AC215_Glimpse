"""The MCP server forwards every tool to the API; these tests check the tool
registry and argument cleaning without a live API."""

import json

import httpx

from app import server


async def test_all_tools_registered():
    names = {t.name for t in await server.mcp.list_tools()}
    assert {"library_overview", "search_photos", "count_photos", "photo_stats", "get_photo", "list_collections", "list_photos"} <= names


def test_call_drops_empty_args(monkeypatch):
    captured = {}

    def fake_post(path, json=None):
        captured["path"], captured["json"] = path, json
        return httpx.Response(200, json={"name": "search_photos", "result": {"results": []}, "summary": ""}, request=httpx.Request("POST", "http://x"))

    monkeypatch.setattr(server.http, "post", fake_post)
    out = server._call("search_photos", query="a dog", k=8, country="", city=None)
    assert captured["path"] == "/api/v1/tools/search_photos"
    assert captured["json"] == {"query": "a dog", "k": 8}
    assert json.loads(out) == {"results": []}
