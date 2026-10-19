"""Processor entry point: initial batch over the whole library, then a watch
loop that picks up new files (uploads from the app) every few seconds."""

from __future__ import annotations

import logging
import sys
import time

from . import config, db
from .embed_client import EmbedClient
from .pipeline import Processor, data_version, discover
from .vectorstore import VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
log = logging.getLogger("glimpse.processor")
for noisy in ("httpx", "httpcore", "chromadb"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


def main() -> int:
    config.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    conn = db.connect()
    embed = EmbedClient()
    embed.wait_ready()
    store = VectorStore()
    proc = Processor(conn, embed, store)

    mode = "initial"
    while True:
        try:
            files = discover(config.LIBRARY_DIR)
            known = db.known_paths(conn)
            new = [f for f in files if f not in known]
            repaired = proc.repair_missing_vectors() if mode == "initial" else 0
            if new:
                log.info("%s: %d files on disk, %d new", mode, len(files), len(new))
                counts = proc.ingest(new, mode)
                proc.regroup()
                log.info("%s batch done: %s", mode, counts)
            elif mode == "initial":
                log.info("initial: %d files on disk, nothing new (data version %s)", len(files), data_version())
                run_id = db.start_run(conn, "initial", proc.model_name, data_version())
                db.finish_run(conn, run_id, n_scanned=len(files), n_new=0, n_aliases=0, n_failed=0)
                if repaired:
                    proc.regroup()
            if mode == "initial":
                config.INITIAL_DONE_MARKER.write_text(str(int(time.time())))
                log.info("initial batch complete; watching %s every %.0fs", config.LIBRARY_DIR, config.WATCH_INTERVAL_SECONDS)
                mode = "watch"
        except Exception:
            log.exception("processor loop error; retrying")
            try:
                conn.rollback()
            except Exception:
                conn = db.connect()
                proc.conn = conn
        time.sleep(config.WATCH_INTERVAL_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
