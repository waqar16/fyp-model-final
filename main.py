"""Entrypoint for the modern face recognition CLI and API."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from face_rec.cli import cli  # noqa: E402

if __name__ == "__main__":
    cli()
