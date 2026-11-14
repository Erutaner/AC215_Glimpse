"""JSON logs that Cloud Logging understands.

Cloud Run sends every line a container writes to stdout to Cloud Logging. A
line that is a JSON object becomes a structured entry: `severity` sets the
level, `message` is the summary line, `logging.googleapis.com/trace` groups
the entry with its request, and every other key is searchable as
jsonPayload.<key>. Locally the same lines are readable JSON.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time

_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
                    + f".{int(record.msecs):03d}Z",
        }
        entry.update({k: v for k, v in vars(record).items() if k not in _RESERVED and not k.startswith("_")})
        if record.exc_info:
            entry["stack_trace"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str, ensure_ascii=False)


def setup(level: str | None = None) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level or os.environ.get("LOG_LEVEL", "INFO"))
    # uvicorn's own access log would duplicate the request entries written by the API.
    logging.getLogger("uvicorn.access").disabled = True
    for name in ("google", "urllib3", "httpx", "fsspec", "gcsfs", "faiss.loader"):
        logging.getLogger(name).setLevel(logging.WARNING)


def trace_field(header: str | None, project: str | None) -> dict:
    """Link a log entry to its request: X-Cloud-Trace-Context is 'TRACE_ID/SPAN;o=1'."""
    if not header or not project:
        return {}
    trace_id = header.split("/", 1)[0]
    return {"logging.googleapis.com/trace": f"projects/{project}/traces/{trace_id}"}
