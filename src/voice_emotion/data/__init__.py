"""Dataset manifests and speaker-independent splits."""

from voice_emotion.data.datasets import (
    EmotionSpectrogramDataset,
    build_emouerj_manifest,
    scan_emoprosodyport,
    scan_emouerj,
)
from voice_emotion.data.splits import (
    SpeakerFold,
    make_speaker_independent_folds,
    verify_no_speaker_leakage,
)

__all__ = [
    "EmotionSpectrogramDataset",
    "SpeakerFold",
    "build_emouerj_manifest",
    "make_speaker_independent_folds",
    "scan_emoprosodyport",
    "scan_emouerj",
    "verify_no_speaker_leakage",
]
