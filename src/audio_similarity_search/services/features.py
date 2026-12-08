"""Pure-Python acoustic feature extraction and WAV demo library builder."""

from __future__ import annotations

import io
import math
import struct
import wave
from pathlib import Path

from audio_similarity_search.models import AudioFeatures

BAND_FREQS_HZ: tuple[float, ...] = (
    65.0,
    130.0,
    260.0,
    520.0,
    1040.0,
    2080.0,
    4160.0,
    7000.0,
)


def _read_pcm_mono(wav_bytes: bytes) -> tuple[list[float], int]:
    """Read 16-bit PCM WAV bytes into normalized mono float samples in [-1, 1]."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())

    if sampwidth != 2:
        raise ValueError(f"Only 16-bit PCM WAV files are supported (got {sampwidth * 8}-bit)")
    total_ints = len(frames) // 2
    unpacked = struct.unpack(f"<{total_ints}h", frames)

    if channels == 1:
        mono = [v / 32768.0 for v in unpacked]
    else:
        mono = []
        for idx in range(0, len(unpacked), channels):
            chunk = unpacked[idx : idx + channels]
            mono.append(sum(chunk) / (len(chunk) * 32768.0))
    return mono, sr


def _goertzel_magnitude(samples: list[float], target_hz: float, sr: int) -> float:
    """Compute magnitude of `target_hz` via Goertzel DFT filter."""
    if not samples or target_hz >= sr / 2.0:
        return 0.0
    n = len(samples)
    k = round(n * target_hz / sr)
    omega = (2.0 * math.pi * k) / n
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = x + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    return math.sqrt(max(0.0, power)) / max(1, n)


def extract_wav_features(source: Path | bytes) -> AudioFeatures:
    """Extract normalized spectral-band + envelope vector from a WAV path or bytes."""
    wav_bytes = source.read_bytes() if isinstance(source, Path) else source
    samples, sr = _read_pcm_mono(wav_bytes)
    if not samples:
        raise ValueError("Audio clip contains zero frames")

    # Down-slice to <= 4096 samples around peak onset for fast deterministic Goertzel analysis
    window = samples[:4096]
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))

    crossings = sum(
        1 for i in range(1, len(samples)) if (samples[i - 1] >= 0.0) != (samples[i] >= 0.0)
    )
    zcr = crossings / max(1, len(samples) - 1)

    split_pt = max(1, len(samples) // 5)
    head_rms = math.sqrt(sum(x * x for x in samples[:split_pt]) / split_pt)
    tail = samples[split_pt:] or samples
    tail_rms = math.sqrt(sum(x * x for x in tail) / len(tail))
    attack_ratio = min(1.0, head_rms / max(1e-6, head_rms + tail_rms))

    band_mags = [_goertzel_magnitude(window, f, sr) for f in BAND_FREQS_HZ]
    mag_sum = sum(band_mags) + 1e-9
    centroid = sum(f * m for f, m in zip(BAND_FREQS_HZ, band_mags, strict=True)) / mag_sum
    band_norm = [m / mag_sum for m in band_mags]

    raw_vec = [
        min(1.0, rms * 2.0),
        min(1.0, zcr * 2.5),
        attack_ratio,
        min(1.0, centroid / 6000.0),
        *band_norm,
    ]
    vec_norm = math.sqrt(sum(v * v for v in raw_vec)) + 1e-9
    embedding = [round(v / vec_norm, 6) for v in raw_vec]

    return AudioFeatures(
        duration_sec=round(len(samples) / sr, 3),
        sample_rate=sr,
        rms_energy=round(rms, 4),
        zero_crossing_rate=round(zcr, 4),
        spectral_centroid_hz=round(centroid, 1),
        attack_ratio=round(attack_ratio, 4),
        embedding=embedding,
    )


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError("Embedding dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return round(max(-1.0, min(1.0, dot / (na * nb))), 5)


def _synth_wav_bytes(kind: str, sr: int = 22050) -> bytes:
    """Synthesize distinct kick, snare, hat, and pad WAV clips for demos and tests."""
    dur = 0.35 if kind != "pad" else 0.75
    n = int(sr * dur)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        raw = bytearray()
        for i in range(n):
            t = i / sr
            if kind == "kick_deep":
                freq = 135.0 * math.exp(-16.0 * t) + 52.0
                val = 0.85 * math.sin(2.0 * math.pi * freq * t) * math.exp(-5.5 * t)
            elif kind == "kick_punch":
                freq = 160.0 * math.exp(-18.0 * t) + 58.0
                val = 0.82 * math.sin(2.0 * math.pi * freq * t) * math.exp(-6.5 * t)
            elif kind == "hihat_crisp":
                val = (
                    0.55
                    * math.sin(2.0 * math.pi * 5800.0 * t)
                    * math.sin(2.0 * math.pi * 2130.0 * t)
                    * math.exp(-22.0 * t)
                )
            else:
                # Warm sustained chordal pad around 260/520Hz
                val = (
                    0.45
                    * (
                        math.sin(2.0 * math.pi * 260.0 * t)
                        + 0.5 * math.sin(2.0 * math.pi * 520.0 * t)
                    )
                    * (1.0 - math.exp(-8.0 * t))
                )
            raw.extend(struct.pack("<h", int(max(-0.98, min(0.98, val)) * 32767)))
        wf.writeframes(bytes(raw))
    return buf.getvalue()


def write_demo_sample_library(out_dir: Path) -> list[tuple[Path, str]]:
    """Create a small library of synthetic WAV samples in `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("808_kick_sub.wav", "kick_deep", "drums"),
        ("punch_kick_tight.wav", "kick_punch", "drums"),
        ("crisp_closed_hat.wav", "hihat_crisp", "percussion"),
        ("warm_synth_pad.wav", "pad", "synth"),
    ]
    created: list[tuple[Path, str]] = []
    for fname, kind, cat in specs:
        p = out_dir / fname
        p.write_bytes(_synth_wav_bytes(kind))
        created.append((p, cat))
    return created
