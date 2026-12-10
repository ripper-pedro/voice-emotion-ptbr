"""Dataset manifests (emoUERJ PT-BR & EmoProsodyPort PT-PT) and PyTorch Dataset."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from voice_emotion.audio.features import compute_log_mel_spectrogram, spec_augment
from voice_emotion.audio.io import fix_length_window, load_audio_file, trim_and_normalize
from voice_emotion.config import (
    AudioConfig,
    EMOPROSODYPORT_DIR,
    EMOTIONS,
    EMOUERJ_DIR,
    TrainConfig,
)

# emoUERJ (PT-BR): w04a11.wav -> gender=w|m, actor=01..04, emotion=a|h|n|s, index
EMOUERJ_PATTERN = re.compile(r"^([mw])(\d{2})([ahns])(\d+)$", re.IGNORECASE)
EMOUERJ_EMO_MAP = {
    "a": "anger",
    "h": "happiness",
    "s": "sadness",
    "n": "neutral",
}

# EmoProsodyPort (PT-PT, Castro & Lima 2010): 1sA_angry1.wav, 100pA_neutral12.wav
EMOPROSODY_PATTERN = re.compile(r"^(\d+)([sp])([AB])_([a-zA-Z]+)(\d+)$", re.IGNORECASE)
EMOPROSODY_EMO_MAP = {
    "angry": "anger",
    "happy": "happiness",
    "sad": "sadness",
    "neutral": "neutral",
}


def scan_emouerj(root: Path = EMOUERJ_DIR) -> pd.DataFrame:
    """Scan emoUERJ (PT-BR, 377 clips, 8 actors, 4 emotions) into a DataFrame."""
    rows: list[dict[str, object]] = []
    cols = ["path", "corpus", "speaker_id", "gender", "emotion", "utterance_id"]
    if not root.exists():
        return pd.DataFrame(columns=cols)

    for wav_path in sorted(root.rglob("*.wav")):
        match = EMOUERJ_PATTERN.match(wav_path.stem.strip())
        if not match:
            continue
        gender_code, actor_num, emo_code, utt_num = match.groups()
        rows.append(
            {
                "path": str(wav_path.resolve()),
                "corpus": "emouerj",
                "speaker_id": f"emouerj_{gender_code.lower()}{actor_num}",
                "gender": "F" if gender_code.lower() == "w" else "M",
                "emotion": EMOUERJ_EMO_MAP[emo_code.lower()],
                "utterance_id": utt_num,
            }
        )

    return pd.DataFrame(rows, columns=cols)


def scan_emoprosodyport(root: Path = EMOPROSODYPORT_DIR) -> pd.DataFrame:
    """Scan EmoProsodyPort (PT-PT, 228 shared-emotion clips: sentences & pseudosentences)."""
    rows: list[dict[str, object]] = []
    cols = ["path", "corpus", "speaker_id", "gender", "emotion", "utterance_id", "stimulus_type"]
    if not root.exists():
        return pd.DataFrame(columns=cols)

    for wav_path in sorted(root.rglob("*.wav")):
        match = EMOPROSODY_PATTERN.match(wav_path.stem.strip())
        if not match:
            continue
        stim_num, stim_type, spk, emo_raw, emo_idx = match.groups()
        emotion = EMOPROSODY_EMO_MAP.get(emo_raw.lower())
        if emotion is None:
            continue
        rows.append(
            {
                "path": str(wav_path.resolve()),
                "corpus": "emoprosodyport",
                "speaker_id": f"ptpt_{spk.upper()}",
                "gender": "F",
                "emotion": emotion,
                "utterance_id": f"{stim_num}{stim_type.lower()}_{emo_idx}",
                "stimulus_type": "sentence" if stim_type.lower() == "s" else "pseudosentence",
            }
        )

    return pd.DataFrame(rows, columns=cols)


def build_emouerj_manifest(emouerj_dir: Path = EMOUERJ_DIR) -> tuple[pd.DataFrame, list[str]]:
    """Load emoUERJ manifest with canonical integer emotion labels."""
    df = scan_emouerj(emouerj_dir)
    if df.empty:
        raise FileNotFoundError(
            f"emoUERJ audio files not found in {emouerj_dir}. "
            "Run `uv run python scripts/download_data.py` first."
        )
    classes = list(EMOTIONS)
    label_to_idx = {name: i for i, name in enumerate(classes)}
    df = df[df["emotion"].isin(classes)].reset_index(drop=True)
    df["label"] = df["emotion"].map(label_to_idx).astype(int)
    return df, classes


class EmotionSpectrogramDataset(Dataset):
    """PyTorch Dataset returning (1, 64, 301) log-mel spectrograms and class indices.

    Precomputes standardized spectrograms once into RAM and applies SpecAugment,
    random time shifts, and mild spectral jitter on the fly during training.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        audio_config: AudioConfig | None = None,
        train_config: TrainConfig | None = None,
        augment: bool = False,
        spec_cache: dict[str, np.ndarray] | None = None,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.audio_cfg = audio_config or AudioConfig()
        self.train_cfg = train_config or TrainConfig()
        self.augment = augment
        self.cache = spec_cache if spec_cache is not None else {}
        self.rng = np.random.default_rng(seed)

    def _get_spectrogram(self, path: str) -> np.ndarray:
        if path not in self.cache:
            wav = load_audio_file(path, target_sr=self.audio_cfg.sample_rate)
            wav = trim_and_normalize(wav)
            wav = fix_length_window(wav, self.audio_cfg, random_crop=False)
            self.cache[path] = compute_log_mel_spectrogram(wav, self.audio_cfg, standardize=True)
        return self.cache[path]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        log_mel = self._get_spectrogram(str(row["path"]))
        tensor = torch.from_numpy(log_mel.copy()).unsqueeze(0)  # (1, 64, 301)

        if self.augment:
            max_shift = int(tensor.shape[-1] * self.train_cfg.max_time_shift_frac)
            if max_shift >= 1:
                shift = int(self.rng.integers(-max_shift, max_shift + 1))
                if shift != 0:
                    tensor = torch.roll(tensor, shifts=shift, dims=-1)

            gain = float(self.rng.uniform(0.92, 1.08))
            bias = float(self.rng.uniform(-0.08, 0.08))
            tensor = tensor * gain + bias
            if self.train_cfg.noise_std > 0.0:
                tensor = tensor + torch.randn_like(tensor) * float(self.rng.uniform(0.0, 0.06))

            tensor = spec_augment(
                tensor,
                freq_mask_param=self.train_cfg.freq_mask_param,
                time_mask_param=self.train_cfg.time_mask_param,
                num_freq_masks=self.train_cfg.num_freq_masks,
                num_time_masks=self.train_cfg.num_time_masks,
            )

        return tensor, int(row["label"])
