"""FastAPI upload search and library browser for audio-similarity-search."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse

from audio_similarity_search.config import load_settings
from audio_similarity_search.models import IndexedSample, SimilarityMatch
from audio_similarity_search.services.index import SampleIndex


def create_app(db_path: Path | str | None = None) -> FastAPI:
    """Create the FastAPI sample similarity app."""
    settings = load_settings(db_path=db_path)
    index = SampleIndex(settings.db_path)
    app = FastAPI(title="Audio Sample Similarity Search", version="0.1.0")
    app.state.index = index

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/samples", response_model=list[IndexedSample])
    def api_list_samples() -> list[IndexedSample]:
        return index.list_samples()

    @app.post("/api/search", response_model=list[SimilarityMatch])
    async def api_search(
        file: Annotated[UploadFile, File()], top_k: int = 5
    ) -> list[SimilarityMatch]:
        payload = await file.read()
        try:
            return index.search_similar(payload, top_k=top_k)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/", response_class=HTMLResponse)
    def library_page() -> str:
        samples = index.list_samples()
        rows = "".join(
            f"<tr><td>{html.escape(s.name)}</td><td>{html.escape(s.category)}</td>"
            f"<td>{s.features.duration_sec:.2f}s</td>"
            f"<td>{s.features.spectral_centroid_hz:.0f} Hz</td>"
            f"<td>{s.features.attack_ratio:.2f}</td></tr>"
            for s in samples
        )
        return (
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<title>Audio Similarity Search</title></head><body>"
            "<h1>Indexed Audio Sample Library</h1>"
            "<table border='1' cellpadding='6'><tr><th>Name</th><th>Category</th>"
            "<th>Duration</th><th>Centroid</th><th>Attack</th></tr>"
            f"{rows}</table></body></html>"
        )

    return app
