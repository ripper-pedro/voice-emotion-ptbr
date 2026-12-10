"""Evaluation metrics matching the course lecture (UAR, Macro-F1, Confusion Matrix)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> dict[str, object]:
    """Compute UAR (Unweighted Average Recall), Accuracy, Macro-F1, and Confusion Matrices."""
    labels = list(range(len(class_names)))
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    uar = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    per_class = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    cm_raw = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm_raw.astype(np.float64) * 100.0,
        np.where(row_sums == 0, 1, row_sums),
    )

    return {
        "uar": round(uar, 4),
        "uar_pct": round(uar * 100.0, 2),
        "accuracy": round(acc, 4),
        "accuracy_pct": round(acc * 100.0, 2),
        "macro_f1": round(macro_f1, 4),
        "macro_f1_pct": round(macro_f1 * 100.0, 2),
        "chance_pct": round(100.0 / max(1, len(class_names)), 2),
        "per_class_recall": {
            name: round(float(val) * 100.0, 2) for name, val in zip(class_names, per_class)
        },
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_pct": np.round(cm_pct, 1).tolist(),
    }
