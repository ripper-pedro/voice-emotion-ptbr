"""Confusion matrix heatmap plotting (row-normalised, %)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from voice_emotion.config import EMOTION_LABELS


def plot_confusion_matrix(
    cm_pct: list[list[float]] | np.ndarray,
    class_names: list[str],
    title: str,
    output_path: Path,
) -> Path:
    """Save a row-normalized (%) confusion matrix heatmap styled after Slide 20."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(cm_pct, dtype=float)
    labels = [EMOTION_LABELS.get(c, c.title()) for c in class_names]

    fig, ax = plt.subplots(figsize=(5.8, 5.1), dpi=160)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=12)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=10)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Predicted", fontsize=10, fontweight="bold")
    ax.set_ylabel("True", fontsize=10, fontweight="bold")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val >= 55.0 else "#0f172a"
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", color=color, fontsize=9.5, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row recall (%)")
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
