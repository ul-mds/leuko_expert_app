"""Patient-level fold planning that tolerates extremely rare classes.

``StratifiedGroupKFold`` warns (and degrades) when a class has fewer patients
than folds, e.g. Aachen with a single LD patient. ``assign_folds`` instead
spreads each class round-robin over the folds, so a one-patient class simply
appears in exactly one test fold. All arms use the same seeds, hence identical
folds, which makes their results directly comparable (paired).
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Split:
    """Arrays of one data partition."""

    X: np.ndarray
    y: np.ndarray
    ids: np.ndarray


@dataclass
class SiteFold:
    """Train / validation / test partitions of one site for one fold."""

    name: str
    train: Split
    val: Split
    test: Split


def assign_folds(labels: pd.Series, n_folds: int, seed: int) -> pd.Series:
    """Assign every patient to a fold, class by class (rarest class first).

    Args:
        labels: Patient label (index = patient id).
        n_folds: Number of folds.
        seed: Random seed.

    Returns:
        Series ``patient id -> fold`` (0 .. n_folds-1).
    """
    rng = np.random.default_rng(seed)
    counter = int(rng.integers(n_folds))  # random start, so rare cases rotate
    folds = {}
    for cls in labels.value_counts().sort_values().index:
        ids = labels.index[labels == cls].to_numpy().copy()
        rng.shuffle(ids)
        for pid in ids:
            folds[pid] = counter % n_folds
            counter += 1
    return pd.Series(folds)


def _to_split(df: pd.DataFrame, features: list, target: str, id_col: str) -> Split:
    return Split(df[features].to_numpy(dtype=np.float32),
                 df[target].to_numpy(dtype=int),
                 df[id_col].to_numpy())


class FoldPlan:
    """Fold assignment of one site for one repeat; produces ``SiteFold`` objects."""

    def __init__(self, name: str, df: pd.DataFrame, features: list, id_col: str,
                 target_col: str, n_folds: int, val_folds: int, seed: int,
                 verbose: bool = False):
        self.name, self.features = name, features
        self.id_col, self.target_col = id_col, target_col
        self.n_folds, self.val_folds, self.seed = n_folds, val_folds, seed
        self.df = df.reset_index(drop=True)
        self.df[id_col] = self.df[id_col].astype(str)

        per_patient = self.df.groupby(id_col)[target_col]
        self.labels = per_patient.max().astype(int)  # LD if any record is LD
        if (per_patient.nunique() > 1).any():
            logger.warning("[%s] some patients carry both labels; treated as LD", name)
        self.fold_of = assign_folds(self.labels, n_folds, seed)
        self.row_fold = self.df[id_col].map(self.fold_of).to_numpy()

        if verbose:
            counts = self.labels.value_counts()
            n_ld, n_ms = int(counts.get(1, 0)), int(counts.get(0, 0))
            rare = min(n_ld, n_ms)
            logger.info("[%s] patients: LD=%d, MS=%d", name, n_ld, n_ms)
            if rare < n_folds:
                logger.info("[%s] rarest class has only %d patient(s) (< %d folds): "
                            "it appears in %d test fold(s); other folds hold only the "
                            "majority class, so LD-based metrics are not estimable there",
                            name, rare, n_folds, rare)

    def fold(self, k: int) -> SiteFold:
        """Build train / validation / test partitions for fold ``k`` (0-based)."""
        test_mask = self.row_fold == k
        train_df, test_df = self.df[~test_mask], self.df[test_mask]
        train_ids = train_df[self.id_col].unique()
        inner = assign_folds(self.labels.loc[train_ids], self.val_folds,
                             self.seed + 10_000 + k)
        val_mask = train_df[self.id_col].map(inner).to_numpy() == 0
        make = lambda d: _to_split(d, self.features, self.target_col, self.id_col)  # noqa: E731
        return SiteFold(self.name, make(train_df[~val_mask]),
                        make(train_df[val_mask]), make(test_df))
