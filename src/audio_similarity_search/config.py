"""Configuration loader for audio-similarity-search."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    """Index storage and search defaults."""

    db_path: Path
    top_k: int


def load_settings(db_path: str | Path | None = None) -> Settings:
    """Load settings from `.env` and environment variables."""
    load_dotenv()
    raw_db = db_path or os.getenv("SIMILAR_DB_PATH", "data/samples_index.db")
    top_k = int(os.getenv("SIMILAR_TOP_K", "5"))
    return Settings(db_path=Path(raw_db), top_k=max(1, top_k))
