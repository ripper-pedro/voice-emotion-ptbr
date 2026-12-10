"""Audio I/O, resampling, and fixed-length windowing utilities."""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from voice_emotion.config import AudioConfig


def _decode_with_pyav(data: bytes, target_sr: int) -> tuple[np.ndarray, int]:
    """Decode compressed audio formats (webm/opus/mp3/m4a/ogg) via PyAV."""
    import av

    container = av.open(io.BytesIO(data))
    audio_stream = next((s for s in container.streams if s.type == "audio"), None)
    if audio_stream is None:
        raise ValueError("No audio stream found in uploaded file.")

    resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
    chunks: list[np.ndarray] = []
    for frame in container.decode(audio_stream):
        frame.pts = None
        for resampled in resampler.resample(frame):
            arr = resampled.to_ndarray()
            chunks.append(arr.reshape(-1))

    # Flush resampler
    for resampled in resampler.resample(None):
        arr = resampled.to_ndarray()
        chunks.append(arr.reshape(-1))

    container.close()
    if not chunks:
        raise ValueError("Decoded audio stream is empty.")
    waveform = np.concatenate(chunks, axis=0).astype(np.float32)
    return waveform, target_sr


def load_audio_file(path: str | Path, target_sr: int = 16_000) -> np.ndarray:
    """Load any audio file as 1D float32 mono array at `target_sr`."""
    path = Path(path)
    try:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        return np.asarray(audio, dtype=np.float32)
    except Exception:
        return load_audio_bytes(path.read_bytes(), target_sr=target_sr)


def load_audio_bytes(data: bytes, target_sr: int = 16_000) -> np.ndarray:
    """Decode raw audio bytes (WAV, FLAC, OGG, WebM, MP3, M4A) to 16 kHz mono float32."""
    if not data:
        raise ValueError("Empty audio payload.")

    try:
        audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if sr != target_sr:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        return np.asarray(audio, dtype=np.float32)
    except Exception:
        audio, _ = _decode_with_pyav(data, target_sr=target_sr)
        return audio


def trim_and_normalize(waveform: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    """Trim leading/trailing silence and peak-normalize waveform safely."""
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    waveform = np.nan_to_num(waveform, nan=0.0, posinf=0.0, neginf=0.0)
    if waveform.size == 0:
        return waveform

    # Remove DC offset
    waveform = waveform - float(np.mean(waveform))
    trimmed, _ = librosa.effects.trim(waveform, top_db=top_db)
    if trimmed.size >= 1600:  # keep trimmed only if >= 100 ms remains
        waveform = trimmed

    peak = float(np.max(np.abs(waveform)))
    if peak > 1e-6:
        waveform = waveform / peak
    return waveform.astype(np.float32)


def fix_length_window(
    waveform: np.ndarray,
    config: AudioConfig | None = None,
    random_crop: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Pad or crop waveform to the exact 3-second window (48,000 samples)."""
    cfg = config or AudioConfig()
    target_len = cfg.num_samples
    n = waveform.shape[0]

    if n == target_len:
        return waveform.astype(np.float32)

    if n > target_len:
        if random_crop:
            gen = rng or np.random.default_rng()
            start = int(gen.integers(0, n - target_len + 1))
        else:
            # Energy-centered crop: pick the highest-energy window
            stride = cfg.hop_length
            win = target_len
            if n - win <= stride:
                start = (n - win) // 2
            else:
                sq = waveform.astype(np.float64) ** 2
                csum = np.concatenate(([0.0], np.cumsum(sq)))
                starts = np.arange(0, n - win + 1, stride)
                energies = csum[starts + win] - csum[starts]
                start = int(starts[int(np.argmax(energies))])
        return waveform[start : start + target_len].astype(np.float32)

    # Pad shorter audio symmetrically with zeros
    pad_total = target_len - n
    if random_crop:
        gen = rng or np.random.default_rng()
        pad_left = int(gen.integers(0, pad_total + 1))
    else:
        pad_left = pad_total // 2
    pad_right = pad_total - pad_left
    return np.pad(waveform, (pad_left, pad_right), mode="constant").astype(np.float32)
