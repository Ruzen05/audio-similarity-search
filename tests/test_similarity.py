"""Tests for WAV feature extraction, similarity ranking, CLI, and FastAPI upload search."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from audio_similarity_search.cli import app as cli_app
from audio_similarity_search.services.features import write_demo_sample_library
from audio_similarity_search.services.index import SampleIndex
from audio_similarity_search.web import create_app


def test_kick_matches_kick_closer_than_hihat(tmp_path: Path) -> None:
    lib_dir = tmp_path / "samples"
    write_demo_sample_library(lib_dir)

    db_file = tmp_path / "index.db"
    idx = SampleIndex(db_file)
    assert idx.index_directory(lib_dir) == 4

    query_kick = lib_dir / "808_kick_sub.wav"
    matches = idx.search_similar(query_kick, top_k=3, exclude_path=query_kick)
    assert len(matches) == 3
    assert matches[0].sample.name == "punch_kick_tight.wav"
    assert matches[0].similarity > matches[-1].similarity


def test_cli_and_api_search_upload(tmp_path: Path) -> None:
    db_file = tmp_path / "cli_index.db"
    demo_dir = tmp_path / "demo"
    runner = CliRunner()

    res_seed = runner.invoke(
        cli_app,
        ["seed-demo", "--out-dir", str(demo_dir), "--db", str(db_file)],
    )
    assert res_seed.exit_code == 0, res_seed.output

    res_sim = runner.invoke(
        cli_app,
        ["similar", str(demo_dir / "808_kick_sub.wav"), "--top-k", "2", "--db", str(db_file)],
    )
    assert res_sim.exit_code == 0, res_sim.output
    assert "punch_kick_tight.wav" in res_sim.output

    client = TestClient(create_app(db_path=db_file))
    assert client.get("/health").json() == {"status": "ok"}
    with (demo_dir / "crisp_closed_hat.wav").open("rb") as fh:
        resp = client.post(
            "/api/search?top_k=2",
            files={"file": ("crisp_closed_hat.wav", fh, "audio/wav")},
        )
    assert resp.status_code == 200
    top = resp.json()
    assert top[0]["sample"]["name"] == "crisp_closed_hat.wav"
    assert top[0]["similarity"] >= 0.99
