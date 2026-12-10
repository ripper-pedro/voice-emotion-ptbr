"""Speaker-independent cross-validation training engine for pure-CNN SER models."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from voice_emotion.config import ARTIFACTS_DIR, CHECKPOINTS_DIR, PLOTS_DIR, TrainConfig
from voice_emotion.data.datasets import EmotionSpectrogramDataset
from voice_emotion.data.splits import SpeakerFold, make_speaker_independent_folds
from voice_emotion.models.factory import MODEL_METADATA, build_model, count_parameters
from voice_emotion.training.metrics import compute_classification_metrics
from voice_emotion.training.plotting import plot_confusion_matrix


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compute_class_weights(labels: np.ndarray, num_classes: int, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def _make_optimizer(model: nn.Module, model_name: str, cfg: TrainConfig) -> torch.optim.Optimizer:
    if model_name.startswith("transfer_resnet18"):
        head_params = []
        backbone_params = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if ".fc." in name or name.startswith("fc."):
                head_params.append(param)
            else:
                backbone_params.append(param)
        param_groups = []
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": cfg.transfer_lr * 0.35})
        if head_params:
            param_groups.append({"params": head_params, "lr": cfg.transfer_lr})
        return torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)

    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for specs, targets in loader:
        specs = specs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(specs)
        loss = criterion(logits, targets)
        probs = torch.softmax(logits, dim=-1)

        bs = targets.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_targets.append(targets.cpu().numpy())
        all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_probs = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_probs, axis=1)
    return total_loss / max(1, total_n), y_true, y_pred, y_probs


def train_single_fold(
    model_name: str,
    fold: SpeakerFold,
    df: pd.DataFrame,
    class_names: list[str],
    cfg: TrainConfig,
    device: torch.device,
    spec_cache: dict[str, np.ndarray],
    checkpoint_dir: Path,
    pretrained: bool = True,
) -> dict[str, object]:
    """Train one model on one speaker-disjoint fold with early stopping on unseen-speaker UAR."""
    set_seed(cfg.seed + fold.fold_idx * 17)
    train_df = df.iloc[fold.train_indices].reset_index(drop=True)
    val_df = df.iloc[fold.val_indices].reset_index(drop=True)

    train_ds = EmotionSpectrogramDataset(
        train_df,
        audio_config=cfg.audio,
        train_config=cfg,
        augment=True,
        spec_cache=spec_cache,
        seed=cfg.seed + fold.fold_idx,
    )
    val_ds = EmotionSpectrogramDataset(
        val_df,
        audio_config=cfg.audio,
        train_config=cfg,
        augment=False,
        spec_cache=spec_cache,
        seed=cfg.seed + fold.fold_idx,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_model(
        model_name=model_name,
        num_classes=len(class_names),
        dropout=cfg.dropout,
        pretrained=pretrained,
    ).to(device)
    param_stats = count_parameters(model)

    class_weights = _compute_class_weights(train_df["label"].to_numpy(), len(class_names), device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)
    val_criterion = nn.CrossEntropyLoss()

    optimizer = _make_optimizer(model, model_name, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_uar = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_probs: np.ndarray | None = None
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for specs, targets in train_loader:
            specs = specs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(specs)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            scaler.step(optimizer)
            scaler.update()

            bs = targets.size(0)
            running_loss += float(loss.item()) * bs
            seen += bs

        scheduler.step()
        train_loss = running_loss / max(1, seen)

        val_loss, y_true, y_pred, y_probs = _evaluate_loader(model, val_loader, val_criterion, device)
        val_metrics = compute_classification_metrics(y_true, y_pred, class_names)
        val_uar = float(val_metrics["uar"])

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_uar_pct": float(val_metrics["uar_pct"]),
                "val_acc_pct": float(val_metrics["accuracy_pct"]),
            }
        )

        # Select best checkpoint by unseen-speaker UAR (tie-break by lower val_loss)
        improved = (val_uar > best_uar + 1e-4) or (
            abs(val_uar - best_uar) <= 1e-4 and val_loss < best_val_loss
        )
        if improved:
            best_uar = val_uar
            best_val_loss = val_loss
            best_epoch = epoch
            best_probs = y_probs.copy()
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    assert best_state is not None and best_probs is not None
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{model_name}_fold{fold.fold_idx}.pt"
    torch.save(
        {
            "model_name": model_name,
            "fold_idx": fold.fold_idx,
            "class_names": class_names,
            "dropout": cfg.dropout,
            "audio_config": {
                "sample_rate": cfg.audio.sample_rate,
                "duration_sec": cfg.audio.duration_sec,
                "n_fft": cfg.audio.n_fft,
                "win_length": cfg.audio.win_length,
                "hop_length": cfg.audio.hop_length,
                "n_mels": cfg.audio.n_mels,
                "fmin": cfg.audio.fmin,
                "fmax": cfg.audio.fmax,
                "top_db": cfg.audio.top_db,
            },
            "val_speakers": list(fold.val_speakers),
            "best_epoch": best_epoch,
            "best_val_uar": round(best_uar, 4),
            "state_dict": best_state,
        },
        ckpt_path,
    )

    y_val_true = val_df["label"].to_numpy()
    y_val_pred = np.argmax(best_probs, axis=1)
    fold_metrics = compute_classification_metrics(y_val_true, y_val_pred, class_names)

    return {
        "fold_idx": fold.fold_idx,
        "val_speakers": list(fold.val_speakers),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "best_epoch": best_epoch,
        "checkpoint": str(ckpt_path.name),
        "metrics": fold_metrics,
        "params": param_stats,
        "val_indices": fold.val_indices,
        "val_probs": best_probs,
        "history": history,
    }


def run_cv_experiment(
    df: pd.DataFrame,
    class_names: list[str],
    dataset_mode: str,
    cfg: TrainConfig,
    artifacts_dir: Path = ARTIFACTS_DIR,
    pretrained: bool = True,
) -> dict[str, object]:
    """Run full speaker-independent CV across all selected CNN models and save artifacts."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    folds = make_speaker_independent_folds(df, n_folds=cfg.n_folds, seed=cfg.seed)
    print(
        f"Dataset mode: {dataset_mode} | {len(df)} clips | "
        f"{df['speaker_id'].nunique()} speakers | {len(class_names)} classes: {class_names}"
    )
    for f in folds:
        print(
            f"  Fold {f.fold_idx}: train={len(f.train_indices)} clips ({len(f.train_speakers)} spk) | "
            f"val={len(f.val_indices)} clips (unseen spk: {list(f.val_speakers)})"
        )

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = artifacts_dir / "checkpoints"
    plots_dir = artifacts_dir / "plots"
    df.to_csv(artifacts_dir / "manifest.csv", index=False)

    # Precompute log-mel spectrograms once across all models and folds
    print("Precomputing (64, 301) log-mel spectrograms into RAM...", flush=True)
    t_pre = time.perf_counter()
    spec_cache: dict[str, np.ndarray] = {}
    warmup_ds = EmotionSpectrogramDataset(df, audio_config=cfg.audio, train_config=cfg, augment=False, spec_cache=spec_cache)
    for i in range(len(warmup_ds)):
        warmup_ds._get_spectrogram(str(df.iloc[i]["path"]))
    print(f"Cached {len(spec_cache)} spectrograms in {time.perf_counter() - t_pre:.1f}s.", flush=True)

    all_model_results: dict[str, dict[str, object]] = {}
    y_true_all = df["label"].to_numpy()

    for model_name in cfg.models:
        t0 = time.perf_counter()
        print(f"\n=== Training {model_name} ({cfg.n_folds}-fold Speaker-Independent CV) ===", flush=True)
        oof_probs = np.zeros((len(df), len(class_names)), dtype=np.float32)
        fold_summaries: list[dict[str, object]] = []
        param_stats: dict[str, int] = {}

        for fold in folds:
            res = train_single_fold(
                model_name=model_name,
                fold=fold,
                df=df,
                class_names=class_names,
                cfg=cfg,
                device=device,
                spec_cache=spec_cache,
                checkpoint_dir=ckpt_dir,
                pretrained=pretrained,
            )
            oof_probs[res["val_indices"]] = res["val_probs"]
            param_stats = res["params"]
            fm = res["metrics"]
            print(
                f"  [{model_name} | fold {fold.fold_idx}] best_ep={res['best_epoch']:02d} | "
                f"UAR={fm['uar_pct']:5.1f}% | Acc={fm['accuracy_pct']:5.1f}% | "
                f"F1={fm['macro_f1_pct']:5.1f}% | unseen={res['val_speakers']}"
            )
            fold_summaries.append(
                {
                    "fold_idx": res["fold_idx"],
                    "val_speakers": res["val_speakers"],
                    "n_train": res["n_train"],
                    "n_val": res["n_val"],
                    "best_epoch": res["best_epoch"],
                    "checkpoint": res["checkpoint"],
                    "metrics": fm,
                }
            )

        oof_pred = np.argmax(oof_probs, axis=1)
        oof_metrics = compute_classification_metrics(y_true_all, oof_pred, class_names)
        fold_uars = [float(fs["metrics"]["uar_pct"]) for fs in fold_summaries]
        elapsed = round(time.perf_counter() - t0, 1)

        meta = MODEL_METADATA.get(model_name, {"display_name": model_name, "subtitle": "", "family": "CNN", "description": ""})
        cm_plot = plot_confusion_matrix(
            cm_pct=oof_metrics["confusion_matrix_pct"],
            class_names=class_names,
            title=f"{meta['display_name']} — OOF Speaker-Independent ({dataset_mode})",
            output_path=plots_dir / f"confusion_{model_name}.png",
        )

        print(
            f"--> [{model_name}] OOF Speaker-Independent UAR = {oof_metrics['uar_pct']:.2f}% "
            f"(mean±std across folds: {np.mean(fold_uars):.1f}% ± {np.std(fold_uars):.1f}%) | "
            f"Acc = {oof_metrics['accuracy_pct']:.2f}% | Macro-F1 = {oof_metrics['macro_f1_pct']:.2f}% | "
            f"time = {elapsed}s"
        )

        all_model_results[model_name] = {
            "model_name": model_name,
            "display_name": meta["display_name"],
            "subtitle": meta["subtitle"],
            "family": meta["family"],
            "description": meta["description"],
            "params": param_stats,
            "elapsed_sec": elapsed,
            "oof_metrics": oof_metrics,
            "fold_uar_mean_pct": round(float(np.mean(fold_uars)), 2),
            "fold_uar_std_pct": round(float(np.std(fold_uars)), 2),
            "folds": fold_summaries,
            "confusion_plot": cm_plot.name,
        }

    corpora_counts = df["corpus"].value_counts().to_dict()
    best_model = max(
        all_model_results.keys(),
        key=lambda k: float(all_model_results[k]["oof_metrics"]["uar_pct"]),
    )

    summary = {
        "dataset_mode": dataset_mode,
        "corpora": corpora_counts,
        "total_clips": int(len(df)),
        "total_speakers": int(df["speaker_id"].nunique()),
        "speakers": sorted(df["speaker_id"].unique().tolist()),
        "class_names": class_names,
        "class_counts": df["emotion"].value_counts().to_dict(),
        "n_folds": len(folds),
        "evaluation_protocol": "Leave-Speakers-Out Cross-Validation (zero speaker overlap)",
        "device": str(device),
        "best_model": best_model,
        "models": all_model_results,
    }

    results_path = artifacts_dir / "results.json"
    results_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full evaluation summary to: {results_path}")
    return summary
