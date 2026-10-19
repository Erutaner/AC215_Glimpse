"""Run the experiments. Flags via env:
  RUN_BENCHMARK=1   zero-shot CLIP benchmarks on COCO/Flickr (needs the GPU to be quick)
  RUN_LIBRARY=1     evaluate the deployed pipeline on this library
  RUN_CHAT=1        include the photo-assistant QA (calls the language model)
  BENCH_LIMIT=N     use only the first N images per benchmark dataset (smoke test)
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stdout)
for noisy in ("httpx", "httpcore", "chromadb", "datasets", "huggingface_hub", "google_genai.models"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("glimpse.eval")

OUT = Path(os.environ.get("EXPERIMENTS_DIR", "/app/experiments"))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("RUN_BENCHMARK", "1") == "1":
        from . import benchmark

        limit = int(os.environ["BENCH_LIMIT"]) if os.environ.get("BENCH_LIMIT") else None
        benchmark.run(OUT, limit=limit)
    if os.environ.get("RUN_LIBRARY", "1") == "1":
        from . import library_eval

        library_eval.run(OUT, with_chat=os.environ.get("RUN_CHAT", "1") == "1")
    from . import report

    text = report.write(OUT)
    log.info("report written to %s\n%s", OUT / "REPORT.md", text[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
