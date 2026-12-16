"""Runnable package entry point (`python -m lats_search`)."""

from __future__ import annotations

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
