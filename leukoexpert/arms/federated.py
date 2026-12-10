"""Arm: federated learning; sites train locally and share only model updates.

* logreg: exact federated Newton. Sites share gradient/Hessian sums; the result
          equals pooled training (no ordering effect, no forgetting).
* mlp:    FedAvg / FedProx. Sites train locally for a few epochs per round and
          the server averages parameters weighted by site size.
"""

import numpy as np

from leukoexpert.arms.base import (FoldContext, calibrate_threshold, class_counts,
                       predict_rows, weights_for)


def _federated_newton(ctx: FoldContext, sites: list, weights: list) -> np.ndarray:
    learner, rounds = ctx.learner, ctx.params["fed_rounds"]
    state = learner.init_state(ctx.n_features)
    for t in range(1, rounds + 1):
        stats = [learner.suff_stats(state, s.train.X, s.train.y, w)
                 for s, w in zip(sites, weights)]
        grad = sum(g for g, _ in stats)
        hess = sum(h for _, h in stats)
        state, step = learner.newton_step(state, grad, hess)
        ctx.progress.round(t, rounds, f"|step|={step:.2e}")
        if step < learner.tol:
            ctx.progress.stage(f"converged after {t} rounds")
            break
    return state


def _fedavg(ctx: FoldContext, sites: list, weights: list) -> np.ndarray:
    learner, rounds = ctx.learner, ctx.params["fed_rounds"]
    mu, local = ctx.params.get("fed_mu", 0.0), ctx.params["fed_local_budget"]
    sizes = np.array([len(s.train.y) for s in sites], dtype=float)
    state = learner.init_state(ctx.n_features)
    for t in range(1, rounds + 1):
        locals_ = [learner.train(state, s.train.X, s.train.y, w, budget=local,
                                 mu=mu, anchor=state)
                   for s, w in zip(sites, weights)]
        state = np.average(np.stack(locals_), axis=0, weights=sizes)
        loss = sum(learner.loss_sum(state, s.train.X, s.train.y, w)
                   for s, w in zip(sites, weights)) / sizes.sum()
        ctx.progress.round(t, rounds, f"global train loss={loss:.4f}")
    return state


def fit_global(ctx: FoldContext) -> np.ndarray:
    """Federated training on every site's ``train`` partition; returns the global model.

    Also used by the final-training stage (where ``train`` holds a site's full data).
    """
    sites = list(ctx.sites.values())
    n_pos, n_neg = class_counts(sites)
    ctx.progress.stage(f"Federated training (class counts shared: LD={n_pos}, MS={n_neg})")
    weights = [weights_for(sites, s.train.y) for s in sites]
    train = _federated_newton if ctx.learner.name == "logreg" else _fedavg
    return train(ctx, sites, weights)


def run_fold(ctx: FoldContext):
    """Federated training over both stations, then count-grid threshold round."""
    state = fit_global(ctx)
    ctx.final_state = state
    thr = calibrate_threshold(ctx, state, list(ctx.sites.values()))
    return predict_rows(ctx, state, thr, "final")
