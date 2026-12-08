# Audio Similarity Search

[![CI](https://github.com/Ruzen05/audio-similarity-search/actions/workflows/ci.yml/badge.svg)](https://github.com/Ruzen05/audio-similarity-search/actions/workflows/ci.yml)

A zero-C-dependency audio sample similarity engine that indexes WAV files using multi-band Goertzel spectral profiles, zero-crossing rate, spectral centroid, and attack/decay envelope features, then retrieves closest sonic matches via cosine vector similarity.

## Architecture

```mermaid
flowchart LR
    Wav[WAV Reference / Library Clips] --> Extractor[Goertzel 8-Band + Envelope Extractor]
    Extractor --> Index[SampleIndex SQLite Vector Store]
    Query[Query Clip Upload / CLI Path] --> Extractor
    Extractor --> Ranker[Cosine Similarity Ranker]
    Index --> Ranker
```

## Quickstart

```bash
uv sync --dev
uv run sample-search seed-demo --out-dir samples
uv run sample-search similar samples/808_kick_sub.wav --top-k 3
```

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

## License

MIT
