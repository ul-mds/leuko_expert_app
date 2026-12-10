"""Permutation feature importance (standard definition) for all learners.

For every feature the column is shuffled ``n_permutations`` times on held-out
data and the drop in performance is recorded::

    importance = score(original data) - score(feature permuted)

Larger = the model relies more on that symptom group. Scores supported:

* ``roc_auc``  (default, as in the original analysis): drop in AUROC.
* ``log_loss``: increase in log-loss. Unlike AUROC it is additive over
  patients, so each site could compute it locally and share only one number
  per feature (privacy-friendly variant for a real federation).

Scopes: ``pooled`` (all test patients) and each station where both classes have
at least ``min_class`` samples (Aachen is skipped while it has a single LD case).
In this pipeline importance is computed in the simulation on held-out folds;
nothing in it is shared with another site.
"""

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

SCORINGS = ("roc_auc", "log_loss")


def _score(y: np.ndarray, p: np.ndarray, scoring: str) -> float:
    """Performance score where higher is better."""
    if scoring == "roc_auc":
        return roc_auc_score(y, p)
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))  # = -log_loss


def permutation_importance(predict, X: np.ndarray, y: np.ndarray, n_permutations: int,
                           seed: int, scoring: str = "roc_auc") -> tuple:
    """Permutation importance of every feature.

    Args:
        predict: Function ``X -> P(LD)``.
        X: Held-out features (n_samples, n_features).
        y: Held-out labels.
        n_permutations: Shuffles per feature.
        seed: Random seed.
        scoring: ``"roc_auc"`` or ``"log_loss"``.

    Returns:
        ``(mean, std)`` arrays over permutations, one value per feature.
    """
    if scoring not in SCORINGS:
        raise ValueError(f"Unknown importance scoring '{scoring}'. Choose from {SCORINGS}")
    rng = np.random.default_rng(seed)
    X = X.copy()
    baseline = _score(y, predict(X), scoring)
    mean, std = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        original = X[:, j].copy()
        drops = np.empty(n_permutations)
        for r in range(n_permutations):
            X[:, j] = rng.permutation(original)
            drops[r] = baseline - _score(y, predict(X), scoring)
        X[:, j] = original
        mean[j], std[j] = drops.mean(), drops.std()
    return mean, std


def _scopes(sites: dict, min_class: int, scoring: str):
    """Yield ``(scope, X, y)`` for pooled data and each estimable station."""
    sets = {name: (s.X, s.y) for name, s in sites.items()}
    sets = {"pooled": (np.vstack([v[0] for v in sets.values()]),
                       np.concatenate([v[1] for v in sets.values()])), **sets}
    for scope, (X, y) in sets.items():
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        if scoring == "roc_auc" and (n_pos < min_class or n_neg < min_class):
            logger.debug("importance scope %s skipped (n_pos=%d, n_neg=%d)", scope, n_pos, n_neg)
            continue
        if scoring == "log_loss" and len(y) < 2 * min_class:
            continue
        yield scope, X, y


def importance_table(learner, state, splits: dict, features: list, n_permutations: int,
                     seed: int, scoring: str, min_class: int) -> pd.DataFrame:
    """Importance of all features for one fitted model on the given data splits.

    Args:
        learner: Learner providing ``predict_proba``.
        state: Fitted model state.
        splits: ``{station: Split}`` of held-out (or development) data.
        features: Feature names, in model input order.
        n_permutations: Shuffles per feature.
        seed: Random seed.
        scoring: ``"roc_auc"`` or ``"log_loss"``.
        min_class: Minimum samples per class for a scope to be estimable.

    Returns:
        Long table with one row per scope and feature.
    """
    frames = []
    predict = lambda X: learner.predict_proba(state, X)  # noqa: E731
    for scope, X, y in _scopes(splits, min_class, scoring):
        mean, std = permutation_importance(predict, X, y, n_permutations, seed, scoring)
        frames.append(pd.DataFrame({"scope": scope, "feature": features,
                                    "importance_mean": mean, "importance_std": std,
                                    "n_test": len(y), "scoring": scoring}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarise_importance(by_fold: pd.DataFrame) -> pd.DataFrame:
    """Average importance over folds and repeats per arm / scope / feature.

    Columns: ``importance_mean`` (mean over fold runs), ``importance_std`` (std over
    fold runs), ``frac_positive`` (share of fold runs with importance > 0),
    ``n_runs`` and ``rank`` (1 = most important within scope).
    """
    keys = ["arm", "model", "stage", "scope", "feature"]
    grouped = by_fold.groupby(keys)["importance_mean"]
    summary = grouped.agg(importance_mean="mean", importance_std="std",
                          frac_positive=lambda v: float((v > 0).mean()),
                          n_runs="size").reset_index()
    summary["rank"] = (summary.groupby(["arm", "model", "stage", "scope"])
                       ["importance_mean"].rank(ascending=False, method="first").astype(int))
    return summary.sort_values(["scope", "rank"]).reset_index(drop=True)
