"""Speaker-independent cross-validation splits with strict anti-leakage guarantees.

Follows Lecture Slide 7:
  "Our rule: no speaker ever appears in two splits.
   Few speakers? Leave-speakers-out cross-validation, so every number is on unseen voices."
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


@dataclass(frozen=True)
class SpeakerFold:
    fold_idx: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    train_speakers: tuple[str, ...]
    val_speakers: tuple[str, ...]


def make_speaker_independent_folds(
    df: pd.DataFrame,
    n_folds: int = 4,
    seed: int = 42,
) -> list[SpeakerFold]:
    """Create speaker-disjoint cross-validation folds balanced by gender and corpus.

    For emoUERJ (8 speakers: 4 F + 4 M) with n_folds=4, each fold holds out
    exactly 1 female + 1 male unseen speaker (Leave-2-Speakers-Out CV).
    For larger speaker pools (e.g. VERBO or emoUERJ+VERBO), uses stratified
    speaker-group assignment so every fold has balanced corpora, genders, and labels.
    """
    if "speaker_id" not in df.columns or "label" not in df.columns:
        raise ValueError("DataFrame must contain 'speaker_id' and 'label' columns.")

    unique_speakers = sorted(df["speaker_id"].unique().tolist())
    n_speakers = len(unique_speakers)
    if n_speakers < 2:
        raise ValueError(f"Need at least 2 distinct speakers for speaker-independent split, got {n_speakers}.")

    actual_folds = min(n_folds, n_speakers)

    # Check if we can do deterministic gender+corpus-balanced Leave-Speakers-Out pairing
    spk_meta = (
        df.groupby("speaker_id", as_index=False)
        .agg(corpus=("corpus", "first"), gender=("gender", "first"), count=("label", "size"))
        .sort_values(["corpus", "gender", "speaker_id"])
        .reset_index(drop=True)
    )

    rng = np.random.default_rng(seed)

    # Assign speakers round-robin within each (corpus, gender) stratum for optimal balance
    speaker_to_fold: dict[str, int] = {}
    fold_cursor = 0
    for (_, _), group in spk_meta.groupby(["corpus", "gender"], sort=True):
        spks = group["speaker_id"].tolist()
        rng.shuffle(spks)
        for spk in spks:
            speaker_to_fold[spk] = fold_cursor % actual_folds
            fold_cursor += 1

    # Verify every fold has at least one sample of each class; if not, fall back to StratifiedGroupKFold
    fold_assignments = df["speaker_id"].map(speaker_to_fold).to_numpy()
    n_classes = df["label"].nunique()
    balanced_ok = all(
        df.loc[fold_assignments == f, "label"].nunique() == n_classes
        and df.loc[fold_assignments != f, "label"].nunique() == n_classes
        for f in range(actual_folds)
    )

    folds: list[SpeakerFold] = []
    if balanced_ok:
        all_idx = np.arange(len(df))
        for f in range(actual_folds):
            val_mask = fold_assignments == f
            train_idx = all_idx[~val_mask]
            val_idx = all_idx[val_mask]
            train_spks = tuple(sorted(df.iloc[train_idx]["speaker_id"].unique().tolist()))
            val_spks = tuple(sorted(df.iloc[val_idx]["speaker_id"].unique().tolist()))
            folds.append(SpeakerFold(f, train_idx, val_idx, train_spks, val_spks))
    else:
        sgkf = StratifiedGroupKFold(n_splits=actual_folds, shuffle=True, random_state=seed)
        for f, (train_idx, val_idx) in enumerate(sgkf.split(df, df["label"], groups=df["speaker_id"])):
            train_spks = tuple(sorted(df.iloc[train_idx]["speaker_id"].unique().tolist()))
            val_spks = tuple(sorted(df.iloc[val_idx]["speaker_id"].unique().tolist()))
            folds.append(SpeakerFold(f, train_idx, val_idx, train_spks, val_spks))

    verify_no_speaker_leakage(df, folds)
    return folds


def verify_no_speaker_leakage(df: pd.DataFrame, folds: list[SpeakerFold]) -> None:
    """Hard invariant check: zero speaker overlap in any fold & full out-of-fold coverage."""
    seen_val_indices: list[int] = []
    for fold in folds:
        train_spks = set(df.iloc[fold.train_indices]["speaker_id"].unique())
        val_spks = set(df.iloc[fold.val_indices]["speaker_id"].unique())
        overlap = train_spks & val_spks
        if overlap:
            raise AssertionError(f"Speaker leakage detected in fold {fold.fold_idx}: {sorted(overlap)}")
        seen_val_indices.extend(fold.val_indices.tolist())

    if len(seen_val_indices) != len(df) or set(seen_val_indices) != set(range(len(df))):
        raise AssertionError("Validation folds do not form an exact partition of the dataset.")
