"""Arm: Leipzig-only model (baseline, no knowledge from Aachen)."""

from leukoexpert.arms.base import FoldContext, calibrate_threshold, predict_rows, weights_for


def run_fold(ctx: FoldContext):
    """Train on Leipzig only; evaluate on both stations' test sets."""
    leipzig = ctx.sites["leipzig"]
    w = weights_for([leipzig], leipzig.train.y)

    ctx.progress.stage(f"Local training on Leipzig n={len(leipzig.train.y)}")
    state = ctx.learner.train(ctx.learner.init_state(ctx.n_features),
                              leipzig.train.X, leipzig.train.y, w)
    ctx.final_state = state
    thr = calibrate_threshold(ctx, state, [leipzig])
    return predict_rows(ctx, state, thr, "final")
