"""Central configuration for audio preprocessing, labels, paths, and training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
EMOUERJ_DIR = RAW_DATA_DIR / "emouerj"
EMOPROSODYPORT_DIR = RAW_DATA_DIR / "emoprosodyport"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

# Canonical 4-class emotion set shared by emoUERJ (PT-BR) and EmoProsodyPort (PT-PT)
EMOTIONS = ("anger", "happiness", "sadness", "neutral")

EMOTION_LABELS: dict[str, str] = {
    "anger": "Anger",
    "happiness": "Happiness",
    "sadness": "Sadness",
    "neutral": "Neutral",
}

EMOTION_COLORS: dict[str, str] = {
    "anger": "#ef4444",
    "happiness": "#f59e0b",
    "sadness": "#3b82f6",
    "neutral": "#94a3b8",
}


@dataclass(frozen=True)
class AudioConfig:
    """Audio & Log-Mel Spectrogram parameters matching lecture slides 9 & 13."""

    sample_rate: int = 16_000
    duration_sec: float = 3.0
    n_fft: int = 512
    win_length: int = 400  # 25 ms at 16 kHz
    hop_length: int = 160  # 10 ms at 16 kHz
    n_mels: int = 64
    fmin: float = 50.0
    fmax: float = 8_000.0
    top_db: float = 80.0

    @property
    def num_samples(self) -> int:
        return int(self.sample_rate * self.duration_sec)  # 48,000 samples

    @property
    def num_frames(self) -> int:
        return self.num_samples // self.hop_length + 1  # 301 frames


@dataclass
class TrainConfig:
    """Training hyperparameters for speaker-independent cross-validation."""

    seed: int = 42
    batch_size: int = 32
    epochs: int = 55
    patience: int = 15
    lr: float = 1e-3
    transfer_lr: float = 3e-4
    weight_decay: float = 1e-4
    dropout: float = 0.35
    label_smoothing: float = 0.05
    n_folds: int = 4
    num_workers: int = 0
    # SpecAugment + random time shifts (Slide 17)
    freq_mask_param: int = 10
    time_mask_param: int = 35
    num_freq_masks: int = 2
    num_time_masks: int = 2
    max_time_shift_frac: float = 0.15
    noise_std: float = 0.005
    models: tuple[str, ...] = ("scratch_cnn", "transfer_resnet18", "dilated_cnn")
    audio: AudioConfig = field(default_factory=AudioConfig)
