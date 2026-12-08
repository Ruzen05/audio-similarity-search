"""SQLite sample feature index and cosine similarity matcher."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from audio_similarity_search.models import AudioFeatures, IndexedSample, SimilarityMatch
from audio_similarity_search.services.features import cosine_similarity, extract_wav_features


class SampleIndex:
    """Stores WAV sample metadata + embeddings and executes nearest-neighbor search."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audio_samples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    file_path TEXT NOT NULL UNIQUE,
                    category TEXT NOT NULL,
                    features_json TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _row_to_sample(row: sqlite3.Row) -> IndexedSample:
        return IndexedSample(
            id=int(row["id"]),
            name=str(row["name"]),
            file_path=str(row["file_path"]),
            category=str(row["category"]),
            features=AudioFeatures.model_validate_json(str(row["features_json"])),
        )

    def index_file(self, wav_path: Path | str, category: str = "uncategorized") -> IndexedSample:
        """Extract features from a `.wav` file and upsert into the SQLite index."""
        path = Path(wav_path).resolve()
        features = extract_wav_features(path)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO audio_samples (name, file_path, category, features_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(file_path) DO UPDATE SET
                    name = excluded.name,
                    category = excluded.category,
                    features_json = excluded.features_json
                """,
                (path.name, str(path), category, features.model_dump_json()),
            )
            row = conn.execute(
                "SELECT * FROM audio_samples WHERE file_path = ?", (str(path),)
            ).fetchone()
        assert row is not None
        return self._row_to_sample(row)

    def index_directory(self, directory: Path | str, category: str = "library") -> int:
        """Recursively index all `.wav` files under `directory`."""
        root = Path(directory)
        count = 0
        for wav in sorted(root.rglob("*.wav")):
            self.index_file(wav, category=category)
            count += 1
        return count

    def list_samples(self) -> list[IndexedSample]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audio_samples ORDER BY id ASC").fetchall()
        return [self._row_to_sample(r) for r in rows]

    def search_similar(
        self,
        query: Path | bytes,
        top_k: int = 5,
        exclude_path: Path | None = None,
    ) -> list[SimilarityMatch]:
        """Rank indexed samples by cosine similarity against a query WAV clip."""
        q_feats = extract_wav_features(query)
        exclude_str = str(exclude_path.resolve()) if exclude_path else None
        matches: list[SimilarityMatch] = []
        for sample in self.list_samples():
            if exclude_str and sample.file_path == exclude_str:
                continue
            sim = cosine_similarity(q_feats.embedding, sample.features.embedding)
            centroid_diff = round(
                abs(q_feats.spectral_centroid_hz - sample.features.spectral_centroid_hz), 1
            )
            matches.append(
                SimilarityMatch(
                    sample=sample,
                    similarity=sim,
                    centroid_diff_hz=centroid_diff,
                )
            )
        matches.sort(key=lambda m: (-m.similarity, m.centroid_diff_hz))
        return matches[: max(1, top_k)]
