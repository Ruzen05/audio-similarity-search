"""Domain models for indexed audio samples and similarity results."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AudioFeatures(BaseModel):
    """Acoustic fingerprint and normalized spectral/envelope embedding."""

    duration_sec: float
    sample_rate: int
    rms_energy: float
    zero_crossing_rate: float
    spectral_centroid_hz: float
    attack_ratio: float
    embedding: list[float] = Field(min_length=4)


class IndexedSample(BaseModel):
    """Indexed audio library item."""

    id: int
    name: str
    file_path: str
    category: str
    features: AudioFeatures


class SimilarityMatch(BaseModel):
    """Ranked nearest-neighbor audio sample."""

    sample: IndexedSample
    similarity: float = Field(ge=-1.0, le=1.0)
    centroid_diff_hz: float
