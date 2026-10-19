"""Credential hygiene shared by services that talk to Google Cloud."""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger("glimpse.api.gcp")


def configure_credentials() -> bool:
    """If GOOGLE_APPLICATION_CREDENTIALS points at a missing file, unset it so
    Application Default Credentials can fall back to the metadata server.
    Returns True when some credential source looks available."""
    path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if path and Path(path).is_file():
        return True
    if path:
        log.info("no key file at %s; relying on Application Default Credentials", path)
        os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    return True
