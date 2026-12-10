"""Decision-threshold tuning from shareable confusion-count grids.

Each site scores its own validation data and shares only a (thresholds x 4)
table of counts [TP, FP, TN, FN]. Summing the tables over sites gives exactly
the pooled counts, so a global threshold can be chosen without any patient-level
data leaving a site.

Criteria (all maximised):
    youden        sensitivity + specificity - 1   (prevalence independent; default)
    gmean         sqrt(sensitivity * specificity) (prevalence independent)
    mcc           Matthews correlation coefficient (depends on prevalence)
    f1            F1 of the LD class              (depends on prevalence)
    pr_breakeven  precision == recall point       (depends on prevalence)

With 88 % LD at one site and 0.5 % LD at the other, prevalence-independent
criteria (Youden / G-mean) are the safest choice.
"""

import logging

import numpy as np

logger = logging.getLogger(__name__)

GRID = np.round(np.linspace(0.01, 0.99, 99), 4)
CRITERIA = ("youden", "gmean", "mcc", "f1", "pr_breakeven")


def count_grid(y: np.ndarray, score: np.ndarray, grid: np.ndarray = GRID) -> np.ndarray:
    """Counts [TP, FP, TN, FN] for every threshold in ``grid`` (shape: G x 4)."""
    pos = (y == 1)[:, None]
    pred = score[:, None] >= grid[None, :]
    tp = (pred & pos).sum(0)
    fp = (pred & ~pos).sum(0)
    fn = pos.sum() - tp
    tn = (~pos).sum() - fp
    return np.stack([tp, fp, tn, fn], axis=1).astype(float)


def _criterion_values(counts: np.ndarray, criterion: str) -> np.ndarray:
    tp, fp, tn, fn = counts.T
    sens = tp / np.maximum(tp + fn, 1)
    spec = tn / np.maximum(tn + fp, 1)
    prec = tp / np.maximum(tp + fp, 1)
    if criterion == "youden":
        return sens + spec - 1
    if criterion == "gmean":
        return np.sqrt(sens * spec)
    if criterion == "f1":
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    if criterion == "pr_breakeven":
        return -np.abs(prec - sens)
    if criterion == "mcc":
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return np.where(denom > 0, (tp * tn - fp * fn) / np.where(denom > 0, denom, 1), 0.0)
    raise ValueError(f"Unknown criterion '{criterion}'. Choose from {CRITERIA}")


def select_threshold(counts: np.ndarray, criterion: str = "youden",
                     grid: np.ndarray = GRID) -> float:
    """Pick the threshold maximising ``criterion`` on (summed) validation counts.

    Ties are resolved by taking the middle of the optimal plateau. If the
    validation data contain only one class the default 0.5 is returned.
    """
    n_pos = counts[0, 0] + counts[0, 3]
    n_neg = counts[0, 1] + counts[0, 2]
    if n_pos == 0 or n_neg == 0:
        logger.warning("Validation data contain a single class; using threshold 0.5")
        return 0.5
    values = _criterion_values(counts, criterion)
    best = np.flatnonzero(values >= values.max() - 1e-9)
    return float(grid[best[len(best) // 2]])
