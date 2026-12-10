"""Metrics from saved predictions, with estimability masking for rare classes.

Metrics are computed per scope: ``leipzig``, ``aachen`` and ``pooled``.
``pooled`` sums confusion counts over both stations (what a real federation
could compute from shared counts); its AUC is a *simulated* pooled AUC.
Metrics that need more than ``min_class`` samples of a class are set to NaN,
so e.g. Aachen recall / AUC (a single LD case) are reported as not estimable.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

METRIC_COLS = ["roc_auc", "balanced_accuracy", "recall", "specificity",
               "precision", "f1", "mcc", "accuracy"]


def compute_metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray,
                    min_class: int) -> dict:
    """Compute all metrics for one group of predictions."""
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())

    recall = tp / n_pos if n_pos else np.nan
    spec = tn / n_neg if n_neg else np.nan
    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out = {
        "n_pos": n_pos, "n_neg": n_neg,
        "roc_auc": roc_auc_score(y, score) if n_pos and n_neg else np.nan,
        "balanced_accuracy": (recall + spec) / 2,
        "recall": recall, "specificity": spec,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "mcc": (tp * tn - fp * fn) / denom if denom else 0.0,
        "accuracy": (tp + tn) / len(y),
    }
    if n_pos < min_class:   # LD-based metrics not estimable
        for m in ("roc_auc", "balanced_accuracy", "recall", "precision", "f1", "mcc"):
            out[m] = np.nan
    if n_neg < min_class:   # MS-based metrics not estimable
        for m in ("roc_auc", "balanced_accuracy", "specificity", "mcc"):
            out[m] = np.nan
    return out


def _scopes(group: pd.DataFrame):
    yield "leipzig", group[group["station"] == "leipzig"]
    yield "aachen", group[group["station"] == "aachen"]
    yield "pooled", group


def metrics_by(preds: pd.DataFrame, keys: list, min_class: int) -> pd.DataFrame:
    """Metrics for every group defined by ``keys`` and every scope."""
    rows = []
    for key_values, group in preds.groupby(keys):
        for scope, sub in _scopes(group):
            if sub.empty:
                continue
            rows.append({**dict(zip(keys, key_values)), "scope": scope,
                         "threshold": sub["threshold"].mean(),
                         **compute_metrics(sub["y_true"].to_numpy(),
                                           sub["score"].to_numpy(),
                                           sub["y_pred"].to_numpy(), min_class)})
    return pd.DataFrame(rows)


def summarise_repeats(by_repeat: pd.DataFrame) -> pd.DataFrame:
    """Mean and std across repeats per arm / stage / scope."""
    agg = {m: ["mean", "std"] for m in METRIC_COLS}
    agg.update({"n_pos": "mean", "n_neg": "mean", "threshold": "mean"})
    summary = by_repeat.groupby(["arm", "model", "stage", "scope"]).agg(agg)
    summary.columns = ["_".join(c) if c[1] in ("mean", "std") and c[0] in METRIC_COLS
                       else c[0] for c in summary.columns]
    summary["n_repeats"] = by_repeat.groupby(["arm", "model", "stage", "scope"]).size()
    return summary.reset_index()
