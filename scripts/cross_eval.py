"""Zero-shot cross-dialect evaluation: PT-BR (emoUERJ) models tested on PT-PT (EmoProsodyPort)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from voice_emotion.audio.features import compute_log_mel_spectrogram
from voice_emotion.audio.io import fix_length_window, load_audio_file, trim_and_normalize
from voice_emotion.config import ARTIFACTS_DIR, AudioConfig, EMOPROSODYPORT_DIR, PLOTS_DIR
from voice_emotion.data.datasets import scan_emoprosodyport
from voice_emotion.models.factory import MODEL_METADATA, build_model
from voice_emotion.training.metrics import compute_classification_metrics
from voice_emotion.training.plotting import plot_confusion_matrix


@torch.no_grad()
def run_cross_dialect_evaluation(
    artifacts_dir: Path = ARTIFACTS_DIR,
    ptpt_dir: Path = EMOPROSODYPORT_DIR,
) -> dict[str, object]:
    """Evaluate all trained PT-BR CNN fold ensembles zero-shot on European Portuguese (EmoProsodyPort)."""
    results_path = artifacts_dir / "results.json"
    if not results_path.exists():
        raise FileNotFoundError(f"Missing {results_path}. Run scripts/train.py first.")

    results = json.loads(results_path.read_text(encoding="utf-8"))
    class_names: list[str] = list(results["class_names"])
    label_to_idx = {c: i for i, c in enumerate(class_names)}

    df_all = scan_emoprosodyport(ptpt_dir)
    if df_all.empty:
        raise FileNotFoundError(
            f"EmoProsodyPort audio files not found in {ptpt_dir}. "
            "Run `uv run python scripts/download_data.py` first."
        )

    df = df_all[df_all["emotion"].isin(class_names)].reset_index(drop=True)
    df["label"] = df["emotion"].map(label_to_idx).astype(int)

    audio_cfg = AudioConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(
        f"Cross-dialect zero-shot evaluation: PT-BR (emoUERJ) -> PT-PT (EmoProsodyPort)\n"
        f"Target clips: {len(df)} ({(df['stimulus_type'] == 'sentence').sum()} sentences, "
        f"{(df['stimulus_type'] == 'pseudosentence').sum()} pseudosentences) | "
        f"Speakers: {df['speaker_id'].nunique()} | Classes: {class_names}",
        flush=True,
    )

    # Precompute all target spectrograms once
    specs = []
    for path in df["path"]:
        wav = load_audio_file(path, target_sr=audio_cfg.sample_rate)
        wav = trim_and_normalize(wav)
        wav = fix_length_window(wav, audio_cfg, random_crop=False)
        specs.append(compute_log_mel_spectrogram(wav, audio_cfg, standardize=True))
    x_all = torch.from_numpy(np.stack(specs, axis=0)).unsqueeze(1).to(device)  # (N, 1, 64, 301)

    y_true = df["label"].to_numpy()
    sent_mask = (df["stimulus_type"] == "sentence").to_numpy()
    pseudo_mask = (df["stimulus_type"] == "pseudosentence").to_numpy()

    ckpt_dir = artifacts_dir / "checkpoints"
    cross_models: dict[str, dict[str, object]] = {}

    for model_name, info in results["models"].items():
        if model_name not in MODEL_METADATA:
            continue
        probs_sum = np.zeros((len(df), len(class_names)), dtype=np.float64)
        n_loaded = 0
        for fold_info in info.get("folds", []):
            ckpt_path = ckpt_dir / str(fold_info["checkpoint"])
            if not ckpt_path.exists():
                continue
            payload = torch.load(ckpt_path, map_location=device, weights_only=True)
            net = build_model(
                model_name=model_name,
                num_classes=len(class_names),
                dropout=float(payload.get("dropout", 0.35)),
                pretrained=False,
            ).to(device)
            net.load_state_dict(payload["state_dict"])
            net.eval()

            # Batched inference
            batch_probs = []
            for start in range(0, len(df), 32):
                logits = net(x_all[start : start + 32])
                batch_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            probs_sum += np.concatenate(batch_probs, axis=0)
            n_loaded += 1

        if n_loaded == 0:
            continue

        mean_probs = probs_sum / n_loaded
        y_pred = np.argmax(mean_probs, axis=1)

        overall_m = compute_classification_metrics(y_true, y_pred, class_names)
        sent_m = compute_classification_metrics(y_true[sent_mask], y_pred[sent_mask], class_names)
        pseudo_m = compute_classification_metrics(y_true[pseudo_mask], y_pred[pseudo_mask], class_names)

        cm_plot = plot_confusion_matrix(
            cm_pct=overall_m["confusion_matrix_pct"],
            class_names=class_names,
            title=f"{MODEL_METADATA[model_name]['display_name']} — PT-BR → PT-PT (EmoProsodyPort)",
            output_path=PLOTS_DIR / f"cross_confusion_{model_name}.png",
        )

        print(
            f"  [{model_name:<18}] Overall UAR = {overall_m['uar_pct']:5.2f}% | "
            f"Sentences UAR = {sent_m['uar_pct']:5.2f}% | "
            f"Pseudosentences UAR = {pseudo_m['uar_pct']:5.2f}% | "
            f"Per-class = {overall_m['per_class_recall']}",
            flush=True,
        )

        cross_models[model_name] = {
            "model_name": model_name,
            "display_name": MODEL_METADATA[model_name]["display_name"],
            "uar_pct": overall_m["uar_pct"],
            "sentences_uar_pct": sent_m["uar_pct"],
            "pseudosentences_uar_pct": pseudo_m["uar_pct"],
            "per_class_recall": overall_m["per_class_recall"],
            "confusion_matrix_pct": overall_m["confusion_matrix_pct"],
            "confusion_plot": cm_plot.name,
        }

    best_cross = max(cross_models.keys(), key=lambda k: float(cross_models[k]["uar_pct"]))
    cross_summary = {
        "source_corpus": "emoUERJ (PT-BR)",
        "target_corpus": "EmoProsodyPort (PT-PT)",
        "citation": "Castro & Lima (2010), Behavior Research Methods · PORTULAN CLARIN (CC-BY-NC-ND)",
        "total_clips": int(len(df)),
        "sentences_clips": int(sent_mask.sum()),
        "pseudosentences_clips": int(pseudo_mask.sum()),
        "target_speakers": int(df["speaker_id"].nunique()),
        "class_names": class_names,
        "class_counts": df["emotion"].value_counts().to_dict(),
        "chance_pct": round(100.0 / len(class_names), 2),
        "best_model": best_cross,
        "models": cross_models,
    }

    results["cross_dialect"] = cross_summary
    results_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved cross-dialect results to {results_path}", flush=True)
    return cross_summary


if __name__ == "__main__":
    run_cross_dialect_evaluation()
