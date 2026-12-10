"""Shared building blocks for all learning arms."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from leukoexpert.learners import class_weights, sample_weights
from leukoexpert.progress import Progress
from leukoexpert.thresholds import count_grid, select_threshold


@dataclass
class FoldContext:
    """Everything an arm needs to run one (repeat, fold) unit."""

    arm: str
    model: str
    learner: object
    sites: dict          # {"leipzig": SiteFold, "aachen": SiteFold}
    params: dict         # model parameters incl. budgets (see main.py)
    criterion: str       # threshold criterion
    progress: Progress
    final_state: object = None   # set by each arm: model used for the final predictions

    @property
    def n_features(self) -> int:
        return self.sites["leipzig"].train.X.shape[1]


def class_counts(sites: list) -> tuple:
    """Aggregated training class counts (n_pos, n_neg); only counts are shared."""
    n_pos = sum(int((s.train.y == 1).sum()) for s in sites)
    n_neg = sum(int((s.train.y == 0).sum()) for s in sites)
    return n_pos, n_neg


def weights_for(sites: list, y: np.ndarray) -> np.ndarray:
    """Sample weights for ``y`` using class weights from the given sites' counts."""
    return sample_weights(y, class_weights(*class_counts(sites)))


def calibrate_threshold(ctx: FoldContext, state: np.ndarray, sites: list) -> float:
    """Tune the global threshold from summed validation count grids.

    Each participating site scores its *own* validation data with ``state`` and
    shares only the count grid; the sum is used to choose the threshold.
    """
    total = sum(count_grid(s.val.y, ctx.learner.predict_proba(state, s.val.X))
                for s in sites)
    thr = select_threshold(total, ctx.criterion)
    ctx.progress.stage(f"threshold ({ctx.criterion}) = {thr:.2f} "
                       f"[validation n={int(total[0].sum())}]")
    return thr


def predict_rows(ctx: FoldContext, state: np.ndarray, threshold: float,
                 stage: str) -> pd.DataFrame:
    """Score every site's held-out test patients with the final model/threshold."""
    frames = []
    for name, site in ctx.sites.items():
        score = ctx.learner.predict_proba(state, site.test.X)
        frames.append(pd.DataFrame({
            "arm": ctx.arm, "model": ctx.model, "stage": stage, "station": name,
            "patient_id": site.test.ids, "y_true": site.test.y, "score": score,
            "threshold": threshold, "y_pred": (score >= threshold).astype(int)}))
    return pd.concat(frames, ignore_index=True)
