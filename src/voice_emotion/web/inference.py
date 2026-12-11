"""Multi-model CNN inference engine for live audio predictions and visualizations."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from voice_emotion.audio.features import compute_log_mel_spectrogram, estimate_f0_contour
from voice_emotion.audio.io import fix_length_window, load_audio_bytes, trim_and_normalize
from voice_emotion.config import (
    ARTIFACTS_DIR,
    AudioConfig,
    EMOTION_COLORS,
    EMOTION_LABELS,
    PROJECT_ROOT,
)
from voice_emotion.models.factory import MODEL_METADATA, build_model


class EmotionInferenceEngine:
    """Loads trained speaker-independent CNN fold checkpoints for ensemble inference."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.audio_cfg = AudioConfig()
        self.class_names: list[str] = []
        self.results: dict[str, object] = {}
        self.models: dict[str, list[torch.nn.Module]] = {}
        self.manifest_df: pd.DataFrame | None = None
        self.load()

    def load(self) -> None:
        """Load results.json and all saved fold checkpoints from artifacts_dir."""
        self.models.clear()
        results_path = self.artifacts_dir / "results.json"
        if not results_path.exists():
            self.results = {}
            self.class_names = []
            return

        self.results = json.loads(results_path.read_text(encoding="utf-8"))
        self.class_names = list(self.results.get("class_names", []))

        manifest_path = self.artifacts_dir / "manifest.csv"
        if manifest_path.exists():
            self.manifest_df = pd.read_csv(manifest_path)

        ckpt_dir = self.artifacts_dir / "checkpoints"
        models_meta = self.results.get("models", {})

        for model_name, info in models_meta.items():
            if model_name not in MODEL_METADATA:
                continue
            fold_models: list[torch.nn.Module] = []
            for fold_info in info.get("folds", []):
                ckpt_path = ckpt_dir / str(fold_info["checkpoint"])
                if not ckpt_path.exists():
                    continue
                payload = torch.load(ckpt_path, map_location=self.device, weights_only=True)
                net = build_model(
                    model_name=model_name,
                    num_classes=len(self.class_names),
                    dropout=float(payload.get("dropout", 0.35)),
                    pretrained=False,
                )
                net.load_state_dict(payload["state_dict"])
                net.to(self.device)
                net.eval()
                fold_models.append(net)

            if fold_models:
                self.models[model_name] = fold_models

    @property
    def is_ready(self) -> bool:
        return bool(self.models) and bool(self.class_names)

    def list_models_info(self) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        models_meta = self.results.get("models", {})
        for model_name, fold_list in self.models.items():
            meta = models_meta.get(model_name, {})
            static_meta = MODEL_METADATA.get(model_name, {})
            oof = meta.get("oof_metrics", {})
            items.append(
                {
                    "id": model_name,
                    "display_name": static_meta.get("display_name", meta.get("display_name", model_name)),
                    "subtitle": static_meta.get("subtitle", meta.get("subtitle", "")),
                    "family": static_meta.get("family", meta.get("family", "CNN")),
                    "description": static_meta.get("description", meta.get("description", "")),
                    "num_folds": len(fold_list),
                    "params": meta.get("params", {}),
                    "uar_pct": oof.get("uar_pct"),
                    "accuracy_pct": oof.get("accuracy_pct"),
                    "macro_f1_pct": oof.get("macro_f1_pct"),
                    "fold_uar_mean_pct": meta.get("fold_uar_mean_pct"),
                    "fold_uar_std_pct": meta.get("fold_uar_std_pct"),
                    "confusion_plot": meta.get("confusion_plot"),
                    "num_classes": len(self.class_names),
                }
            )
        return items

    @torch.no_grad()
    def predict_audio_bytes(
        self,
        audio_bytes: bytes,
        selected_models: list[str] | None = None,
    ) -> dict[str, object]:
        """Decode audio, compute signal visualizations, and run selected CNN models."""
        if not self.is_ready:
            raise RuntimeError("No trained models loaded. Run `uv run python scripts/train.py` first.")

        raw_wav = load_audio_bytes(audio_bytes, target_sr=self.audio_cfg.sample_rate)
        orig_duration_sec = round(float(len(raw_wav) / self.audio_cfg.sample_rate), 2)
        trimmed_wav = trim_and_normalize(raw_wav)
        fixed_wav = fix_length_window(trimmed_wav, self.audio_cfg, random_crop=False)

        mel_db = compute_log_mel_spectrogram(fixed_wav, self.audio_cfg, standardize=False)
        mel_std = compute_log_mel_spectrogram(fixed_wav, self.audio_cfg, standardize=True)

        f0_data = estimate_f0_contour(fixed_wav, sr=self.audio_cfg.sample_rate, hop_length=self.audio_cfg.hop_length)

        wf_step = max(1, len(fixed_wav) // 600)
        wf_ds = fixed_wav[::wf_step]
        wf_times = np.linspace(0.0, self.audio_cfg.duration_sec, len(wf_ds))
        spec_ds = mel_db[:, ::2]

        input_tensor = torch.from_numpy(mel_std).unsqueeze(0).unsqueeze(0).to(self.device)
        active = selected_models or list(self.models.keys())
        active = [m for m in active if m in self.models]
        if not active:
            active = list(self.models.keys())

        predictions: list[dict[str, object]] = []
        models_meta = self.results.get("models", {})

        for model_name in active:
            fold_models = self.models[model_name]
            probs_accum = np.zeros(len(self.class_names), dtype=np.float64)
            for net in fold_models:
                logits = net(input_tensor)
                probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
                probs_accum += probs
            mean_probs = probs_accum / len(fold_models)

            best_idx = int(np.argmax(mean_probs))
            best_emo = self.class_names[best_idx]
            meta = models_meta.get(model_name, {})
            static_meta = MODEL_METADATA.get(model_name, {})

            scores = []
            for emo, p in zip(self.class_names, mean_probs):
                scores.append(
                    {
                        "emotion": emo,
                        "label": EMOTION_LABELS.get(emo, emo.title()),
                        "probability": round(float(p), 4),
                        "percent": round(float(p) * 100.0, 1),
                        "color": EMOTION_COLORS.get(emo, "#38bdf8"),
                    }
                )
            scores.sort(key=lambda item: item["probability"], reverse=True)

            predictions.append(
                {
                    "model_id": model_name,
                    "display_name": static_meta.get("display_name", meta.get("display_name", model_name)),
                    "family": static_meta.get("family", meta.get("family", "CNN")),
                    "uar_pct": meta.get("oof_metrics", {}).get("uar_pct"),
                    "top_emotion": best_emo,
                    "top_label": EMOTION_LABELS.get(best_emo, best_emo.title()),
                    "top_color": EMOTION_COLORS.get(best_emo, "#38bdf8"),
                    "confidence_pct": round(float(mean_probs[best_idx]) * 100.0, 1),
                    "scores": scores,
                }
            )

        return {
            "duration_sec": orig_duration_sec,
            "window_sec": self.audio_cfg.duration_sec,
            "sample_rate": self.audio_cfg.sample_rate,
            "class_names": self.class_names,
            "predictions": predictions,
            "waveform": {
                "times_sec": [round(float(t), 3) for t in wf_times],
                "amplitudes": [round(float(v), 4) for v in wf_ds],
            },
            "spectrogram": {
                "n_mels": int(spec_ds.shape[0]),
                "n_frames": int(spec_ds.shape[1]),
                "min_db": round(float(np.min(spec_ds)), 2),
                "max_db": round(float(np.max(spec_ds)), 2),
                "values": np.round(spec_ds, 1).tolist(),
            },
            "f0": f0_data,
        }

    def pick_random_sample(self, emotion: str | None = None) -> dict[str, object]:
        """Return a random audio clip from the local dataset or bundled samples/ fallback."""
        # 1. Try local full corpus manifest when available on disk
        if self.manifest_df is not None and not self.manifest_df.empty:
            pool = self.manifest_df
            if emotion and emotion in set(pool["emotion"]):
                pool = pool[pool["emotion"] == emotion]
            row = pool.iloc[random.randrange(len(pool))]
            raw_path = Path(str(row["path"]))
            path = raw_path if raw_path.is_absolute() else (PROJECT_ROOT / raw_path)
            if path.exists():
                emo = str(row["emotion"])
                return {
                    "path": path,
                    "filename": path.name,
                    "corpus": str(row["corpus"]),
                    "speaker_id": str(row["speaker_id"]),
                    "emotion": emo,
                    "label": EMOTION_LABELS.get(emo, emo.title()),
                }

        # 2. Fallback to lightweight bundled samples/ (for cloud Docker deployment)
        samples_dir = PROJECT_ROOT / "samples"
        meta_file = samples_dir / "samples.json"
        if meta_file.exists():
            items = json.loads(meta_file.read_text(encoding="utf-8"))
            if emotion:
                filtered = [i for i in items if i.get("emotion") == emotion]
                if filtered:
                    items = filtered
            if items:
                chosen = random.choice(items)
                path = samples_dir / str(chosen["filename"])
                if path.exists():
                    return {
                        "path": path,
                        "filename": str(chosen["filename"]),
                        "corpus": str(chosen.get("corpus", "emouerj")),
                        "speaker_id": str(chosen.get("speaker_id", "sample")),
                        "emotion": str(chosen["emotion"]),
                        "label": str(chosen.get("label", EMOTION_LABELS.get(str(chosen["emotion"]), ""))),
                    }

        raise FileNotFoundError("No sample audio files available.")
