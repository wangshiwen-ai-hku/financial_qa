"""Application-level constants shared across backend modules."""

from __future__ import annotations

from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent.resolve()
CHROMA_DB_DIR = (BACKEND_DIR / "chroma_db").resolve()


__all__ = ["APP_DIR", "BACKEND_DIR", "CHROMA_DB_DIR"]
