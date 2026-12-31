"""Resolve the data directory without importing code from it."""

import os
from pathlib import Path


def review_directory():
    if not __debug__:
        raise SystemExit("Assertions are required; do not use -O or -OO.")
    configured = os.environ.get("REVIEW_DATA_DIR")
    if not configured:
        raise SystemExit(
            "Set REVIEW_DATA_DIR to the extracted Review_data directory. "
            "For the public, data-free example run python -I score_grid.py instead."
        )
    root = Path(configured).expanduser().resolve()
    if not (root / "design.json").is_file():
        raise SystemExit(
            "REVIEW_DATA_DIR must be the directory containing design.json."
        )
    return root
