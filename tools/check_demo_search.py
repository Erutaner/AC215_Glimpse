"""Check Glimpse through its frontend origin. Uses only the Python standard library."""

import argparse
import json
import math
import sys
import uuid
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


def require(condition, message):
    if not condition:
        raise ValueError(message)


def post(url, query, k, expected_status, timeout):
    rid = "demo-" + uuid.uuid4().hex
    request = Request(
        url, data=json.dumps({"query": query, "k": k}).encode(),
        headers={"Content-Type": "application/json", "X-Request-ID": rid},
    )
    try:
        response = urlopen(request, timeout=timeout)
    except HTTPError as exc:
        response = exc  # urllib raises even for the expected 422.
    with response:
        require(response.status == expected_status,
                f"k={k}: expected HTTP {expected_status}, got {response.status} (request {rid})")
        require(response.headers.get_all("X-Request-ID") == [rid],
                f"k={k}: missing, duplicate or changed X-Request-ID (sent {rid})")
        data = json.load(response)
    require(isinstance(data, dict), f"k={k}: expected a JSON object")
    return data, rid


def check_results(data, query, k, rid):
    require(data.get("request_id") == rid, "body request_id differs from the request header")
    require(data.get("query") == query and data.get("k") == k, "wrong query or k in response")
    for key in ("index", "model"):
        require(isinstance(data.get(key), str) and data[key].strip(), f"missing {key}")
    count = data.get("photos_searched")
    require(type(count) is int and count >= k, f"need at least {k} indexed photos, got {count!r}")
    rows = data.get("results")
    require(isinstance(rows, list) and len(rows) == k, f"expected {k} results")
    previous = math.inf
    seen = set()
    for rank, row in enumerate(rows, 1):
        require(isinstance(row, dict) and type(row.get("rank")) is int and row["rank"] == rank,
                f"expected rank {rank}")
        score = row.get("score")
        require(type(score) in (float, int) and math.isfinite(score) and score <= previous,
                f"rank {rank}: invalid or out-of-order score")
        previous = score
        for key in ("image_id", "source", "image_url"):
            require(isinstance(row.get(key), str) and row[key].strip(), f"rank {rank}: missing {key}")
        identity = (row["source"], row["image_id"])
        require(identity not in seen, f"rank {rank}: repeated photo")
        seen.add(identity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Frontend origin, e.g. http://localhost:3000")
    parser.add_argument("--query", default="a book about CEOs sitting on a box")
    parser.add_argument("--timeout", type=float, default=30, help="Per-request timeout in seconds")
    parser.add_argument("--expect-index", help="Fail if another bundle is serving")
    parser.add_argument("--expect-count", type=int, help="Expected number of searchable photos")
    args = parser.parse_args()
    query = args.query.strip()
    if not query or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("provide a nonempty query and a positive finite timeout")
    try:
        origin = urlsplit(args.base_url)
        require(origin.scheme in ("http", "https") and origin.hostname and not origin.username
                and origin.path in ("", "/") and not origin.query and not origin.fragment,
                "pass the frontend origin only, without credentials, path, query or fragment")
        url = args.base_url.rstrip("/") + "/api/demo/search"
        data, rid = post(url, query, 3, 200, args.timeout)
        check_results(data, query, 3, rid)
        if args.expect_index is not None:
            require(data["index"] == args.expect_index, f"unexpected index: {data['index']}")
        if args.expect_count is not None:
            require(data["photos_searched"] == args.expect_count,
                    f"unexpected photo count: {data['photos_searched']}")
        error, _ = post(url, query, 0, 422, args.timeout)
        errors = error.get("detail")
        require(isinstance(errors, list) and any(
            isinstance(item, dict) and item.get("loc") == ["body", "k"] for item in errors
        ), "422 did not identify body.k")
    except (ValueError, OSError, HTTPException, OverflowError) as exc:
        print(f"FAIL demo search: {exc}", file=sys.stderr)
        return 1
    print(f"PASS demo search: model={data['model']} index={data['index']} "
          f"photos={data['photos_searched']} ranked=3 invalid_k=422 request_id={rid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
