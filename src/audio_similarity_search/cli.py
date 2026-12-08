"""Typer CLI for audio-similarity-search."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from audio_similarity_search.config import load_settings
from audio_similarity_search.services.features import write_demo_sample_library
from audio_similarity_search.services.index import SampleIndex
from audio_similarity_search.web import create_app

app = typer.Typer(help="Index WAV sound libraries and search by acoustic similarity.")
console = Console()


def _index(db: str | None) -> SampleIndex:
    settings = load_settings(db_path=db)
    return SampleIndex(settings.db_path)


@app.command("seed-demo")
def seed_demo(
    out_dir: Annotated[Path, typer.Option(help="Directory for generated WAV clips.")] = Path(
        "data/demo_samples"
    ),
    db: Annotated[str | None, typer.Option(help="SQLite database path.")] = None,
) -> None:
    """Create synthetic drum/synth WAV samples and index them."""
    idx = _index(db)
    items = write_demo_sample_library(out_dir)
    for wav_path, cat in items:
        idx.index_file(wav_path, category=cat)
    console.print(f"[green]Indexed {len(items)} demo WAV samples[/green] from {out_dir}.")


@app.command("index")
def index_dir(
    directory: Annotated[Path, typer.Argument(help="Directory containing WAV files.")],
    category: Annotated[str, typer.Option(help="Category tag.")] = "library",
    db: Annotated[str | None, typer.Option(help="SQLite database path.")] = None,
) -> None:
    """Index all `.wav` files in a folder."""
    idx = _index(db)
    count = idx.index_directory(directory, category=category)
    console.print(f"[green]Indexed {count} WAV files[/green] from {directory}.")


@app.command("similar")
def similar(
    query_wav: Annotated[Path, typer.Argument(help="Reference `.wav` sample to match against.")],
    top_k: Annotated[int, typer.Option(help="Number of matches to return.")] = 5,
    db: Annotated[str | None, typer.Option(help="SQLite database path.")] = None,
) -> None:
    """Find the most acoustically similar samples to `query_wav`."""
    idx = _index(db)
    matches = idx.search_similar(query_wav, top_k=top_k, exclude_path=query_wav)
    table = Table(title=f"Samples Similar to {query_wav.name}")
    table.add_column("Rank", justify="right")
    table.add_column("Sample")
    table.add_column("Cosine Sim", justify="right")
    table.add_column("Centroid Hz", justify="right")
    for rank, m in enumerate(matches, start=1):
        table.add_row(
            str(rank),
            m.sample.name,
            f"{m.similarity:.4f}",
            f"{m.sample.features.spectral_centroid_hz:.0f}",
        )
    console.print(table)


@app.command("serve")
def serve(
    host: Annotated[str, typer.Option(help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Bind port.")] = 8000,
    db: Annotated[str | None, typer.Option(help="SQLite database path.")] = None,
) -> None:
    """Launch the FastAPI sample search dashboard and upload endpoint."""
    uvicorn.run(create_app(db_path=db), host=host, port=port)
