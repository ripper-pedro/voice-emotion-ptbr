"""Log-Mel Spectrogram extraction, F0 pitch contour, and SpecAugment."""

from __future__ import annotations

import librosa
import numpy as np
import torch

from voice_emotion.config import AudioConfig


def compute_log_mel_spectrogram(
    waveform: np.ndarray,
    config: AudioConfig | None = None,
    standardize: bool = True,
) -> np.ndarray:
    """Compute a (64, 301) log-mel spectrogram in dB (Lecture Slides 9 & 13)."""
    cfg = config or AudioConfig()
    mel = librosa.feature.melspectrogram(
        y=waveform.astype(np.float32),
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        win_length=cfg.win_length,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
        power=2.0,
        center=True,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max, top_db=cfg.top_db).astype(np.float32)

    target_frames = cfg.num_frames
    if log_mel.shape[1] > target_frames:
        log_mel = log_mel[:, :target_frames]
    elif log_mel.shape[1] < target_frames:
        pad_w = target_frames - log_mel.shape[1]
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_w)), mode="edge")

    if standardize:
        mean = float(np.mean(log_mel))
        std = float(np.std(log_mel))
        log_mel = (log_mel - mean) / (std + 1e-6)

    return log_mel.astype(np.float32)


def estimate_f0_contour(
    waveform: np.ndarray,
    sr: int = 16_000,
    hop_length: int = 160,
) -> dict[str, object]:
    """Compute F0 pitch contour (Hz) and summary statistics for waveform overlay."""
    if waveform.size < 512 or float(np.max(np.abs(waveform))) < 1e-5:
        return {"times_sec": [], "f0_hz": [], "f0_mean_hz": None, "f0_std_hz": None}

    f0, voiced_flag, _ = librosa.pyin(
        waveform.astype(np.float32),
        fmin=65.0,
        fmax=500.0,
        sr=sr,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    valid = ~np.isnan(f0) & voiced_flag
    f0_clean = [None if (np.isnan(v) or not vf) else round(float(v), 1) for v, vf in zip(f0, voiced_flag)]

    if np.any(valid):
        f0_vals = f0[valid]
        f0_mean = round(float(np.mean(f0_vals)), 1)
        f0_std = round(float(np.std(f0_vals)), 1)
    else:
        f0_mean = None
        f0_std = None

    return {
        "times_sec": [round(float(t), 3) for t in times],
        "f0_hz": f0_clean,
        "f0_mean_hz": f0_mean,
        "f0_std_hz": f0_std,
    }


def spec_augment(
    spec: torch.Tensor,
    freq_mask_param: int = 10,
    time_mask_param: int = 35,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
) -> torch.Tensor:
    """Apply SpecAugment (frequency & time masking) to a (C, F, T) tensor."""
    augmented = spec.clone()
    _, n_freq, n_time = augmented.shape
    fill_val = float(augmented.mean().item())

    for _ in range(num_freq_masks):
        f = int(torch.randint(0, min(freq_mask_param, n_freq) + 1, (1,)).item())
        if f > 0:
            f0 = int(torch.randint(0, n_freq - f + 1, (1,)).item())
            augmented[:, f0 : f0 + f, :] = fill_val

    for _ in range(num_time_masks):
        t = int(torch.randint(0, min(time_mask_param, n_time) + 1, (1,)).item())
        if t > 0:
            t0 = int(torch.randint(0, n_time - t + 1, (1,)).item())
            augmented[:, :, t0 : t0 + t] = fill_val

    return augmented
