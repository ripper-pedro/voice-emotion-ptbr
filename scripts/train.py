"""Train & evaluate the 3 pure-CNN models on emoUERJ (4-fold Leave-2-Speakers-Out CV)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_emotion.config import ARTIFACTS_DIR, TrainConfig
from voice_emotion.data.datasets import build_emouerj_manifest
from voice_emotion.training.trainer import run_cv_experiment


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train speaker-independent CNNs on emoUERJ (Brazilian Portuguese)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["scratch_cnn", "transfer_resnet18", "dilated_cnn"],
        choices=["scratch_cnn", "transfer_resnet18", "dilated_cnn"],
        help="CNN architectures to train and compare.",
    )
    parser.add_argument("--epochs", type=int, default=55, help="Max epochs per fold.")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--folds", type=int, default=4, help="Speaker-disjoint CV folds.")
    parser.add_argument("--lr", type=float, default=1e-3, help="LR for scratch & dilated CNNs.")
    parser.add_argument("--transfer-lr", type=float, default=3e-4, help="LR for ResNet-18 head.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--artifacts-dir", type=Path, default=ARTIFACTS_DIR, help="Output directory.")
    args = parser.parse_args()

    df, class_names = build_emouerj_manifest()
    cfg = TrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        lr=args.lr,
        transfer_lr=args.transfer_lr,
        n_folds=args.folds,
        models=tuple(args.models),
    )
    run_cv_experiment(
        df=df,
        class_names=class_names,
        dataset_mode="emouerj",
        cfg=cfg,
        artifacts_dir=args.artifacts_dir,
        pretrained=True,
    )


if __name__ == "__main__":
    main()
