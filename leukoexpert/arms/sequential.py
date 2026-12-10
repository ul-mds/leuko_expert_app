"""Arms: sequential site-to-site transfer learning (Leipzig -> Aachen).

Stage A trains on Leipzig. Stage B passes the model to Aachen, which continues
from the learned state. Two variants are provided as separate arms:

* ``sequential_finetune``: plain fine-tuning (mu = 0), prone to forgetting.
* ``sequential_prox``:     proximal fine-tuning, penalising distance to the
                           stage-A model (``prox_mu``), limiting forgetting.
"""

import pandas as pd

from leukoexpert.arms.base import (FoldContext, calibrate_threshold, class_counts,
                       predict_rows, weights_for)
from leukoexpert.learners import class_weights, sample_weights


def _run(ctx: FoldContext, mu: float):
    leipzig, aachen = ctx.sites["leipzig"], ctx.sites["aachen"]

    # ---- Stage A: Leipzig ---------------------------------------------------
    ctx.progress.stage(f"Stage A: training on Leipzig n={len(leipzig.train.y)}")
    w_a = weights_for([leipzig], leipzig.train.y)
    state_a = ctx.learner.train(ctx.learner.init_state(ctx.n_features),
                                leipzig.train.X, leipzig.train.y, w_a)
    thr_a = calibrate_threshold(ctx, state_a, [leipzig])
    rows_a = predict_rows(ctx, state_a, thr_a, "A_leipzig")

    # ---- Stage B: Aachen update (class weights from cumulative counts) ------
    n_pos, n_neg = class_counts([leipzig, aachen])
    w_b = sample_weights(aachen.train.y, class_weights(n_pos, n_neg))
    ctx.progress.stage(f"Stage B: updating on Aachen n={len(aachen.train.y)} "
                       f"(LD={int((aachen.train.y == 1).sum())}), mu={mu}")
    state_b = ctx.learner.train(state_a, aachen.train.X, aachen.train.y, w_b,
                                budget=ctx.params["update_budget"], mu=mu,
                                anchor=state_a)
    ctx.final_state = state_b
    thr_b = calibrate_threshold(ctx, state_b, [leipzig, aachen])  # count-grid round
    rows_b = predict_rows(ctx, state_b, thr_b, "B_aachen_update")
    return pd.concat([rows_a, rows_b], ignore_index=True)


def run_finetune(ctx: FoldContext):
    """Sequential arm with plain fine-tuning (no proximal term)."""
    return _run(ctx, mu=0.0)


def run_prox(ctx: FoldContext):
    """Sequential arm with proximal fine-tuning toward the stage-A model."""
    return _run(ctx, mu=ctx.params["prox_mu"])
