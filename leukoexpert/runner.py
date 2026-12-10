"""Runs one arm over repeats x folds on identical, shared fold plans."""

import logging
from dataclasses import dataclass, field

import pandas as pd

from leukoexpert.arms import ARM_REGISTRY
from leukoexpert.arms.base import FoldContext
from leukoexpert.grouping import META_COLUMNS
from leukoexpert.importance import importance_table
from leukoexpert.learners import build_learner
from leukoexpert.progress import Progress
from leukoexpert.splits import FoldPlan

logger = logging.getLogger(__name__)


@dataclass
class RunConfig:
    """Run settings (assembled from the CONFIG block in main.py)."""

    model: str
    model_params: dict
    n_repeats: int
    n_folds: int
    val_folds: int
    criterion: str
    min_class: int
    random_state: int
    id_col: str
    target_col: str
    excluded_features: tuple
    rare_case_max: int
    primary_metric: str
    output_dir: str = ""
    compute_importance: bool = False      # permutation importance per fold run
    importance_arms: tuple = ()           # arms for which it is computed
    n_permutations: int = 30
    importance_scoring: str = "roc_auc"   # roc_auc | log_loss
    extra: dict = field(default_factory=dict)


def feature_columns(df: pd.DataFrame, cfg: RunConfig) -> list:
    """Model inputs: the symptom-group columns (plus ``sex_*`` if added) except
    ``excluded_features``. Identifier columns and the raw ``sex`` (coded 1/2) never
    enter as numbers."""
    excluded = {*META_COLUMNS, *cfg.excluded_features}
    return [c for c in df.columns if c not in excluded]


def add_sex_features(stations: dict) -> dict:
    """One-hot encode ``sex`` into ``sex_<code>`` columns (codes pooled over stations).

    A missing sex gives zeros in all sex columns. Codes are pooled over stations, so
    every station has identical columns.
    """
    codes = sorted({float(v) for df in stations.values() for v in df["sex"].dropna().unique()})
    out = {}
    for name, df in stations.items():
        df = df.copy()
        for code in codes:
            label = int(code) if code.is_integer() else code
            df[f"sex_{label}"] = (df["sex"] == code).astype(int)
        out[name] = df
    logger.info("Sex one-hot encoded as %s", [c for c in out["leipzig"].columns
                                              if c.startswith("sex_")])
    return out


def check_excluded_features(stations: dict, cfg: RunConfig) -> None:
    """Fail early (typo guard) if an excluded feature is not a column of the data."""
    columns = set(stations["leipzig"].columns)
    missing = [f for f in cfg.excluded_features if f not in columns]
    if missing:
        available = feature_columns(stations["leipzig"], cfg)
        raise KeyError(f"EXCLUDED_FEATURES {missing} not found. Available columns: {available}")


def run_arm(arm: str, stations: dict, cfg: RunConfig, progress: Progress) -> tuple:
    """Run ``n_repeats`` x ``n_folds`` units of one arm.

    Returns:
        ``(predictions, importance)``; importance is empty unless enabled for this arm.
    """
    run_fold = ARM_REGISTRY[arm]
    features = feature_columns(stations["leipzig"], cfg)
    logger.info("===== ARM %s | model %s =====", arm, cfg.model)

    frames, importance = [], []
    want_importance = cfg.compute_importance and arm in cfg.importance_arms
    for repeat in range(1, cfg.n_repeats + 1):
        plans = {name: FoldPlan(name, df, features, cfg.id_col, cfg.target_col,
                                cfg.n_folds, cfg.val_folds,
                                seed=cfg.random_state + 1000 * repeat + i,
                                verbose=(repeat == 1))
                 for i, (name, df) in enumerate(stations.items(), 1)}
        for k in range(cfg.n_folds):
            progress.begin_unit(arm, repeat, cfg.n_repeats, k + 1, cfg.n_folds)
            ctx = FoldContext(
                arm=arm, model=cfg.model,
                learner=build_learner(cfg.model, cfg.model_params,
                                      cfg.random_state + 100 * repeat + k),
                sites={n: p.fold(k) for n, p in plans.items()},
                params=cfg.model_params, criterion=cfg.criterion, progress=progress)
            rows = run_fold(ctx)
            rows["repeat"], rows["fold"] = repeat, k + 1
            frames.append(rows)
            if want_importance and ctx.final_state is not None:
                progress.stage(f"permutation importance ({cfg.n_permutations} shuffles/feature)")
                imp = importance_table(
                    ctx.learner, ctx.final_state, {n: s.test for n, s in ctx.sites.items()},
                    features, cfg.n_permutations,
                    cfg.random_state + 7919 * repeat + k, cfg.importance_scoring, cfg.min_class)
                importance.append(imp.assign(arm=arm, model=cfg.model, stage=rows["stage"].iloc[-1],
                                             repeat=repeat, fold=k + 1))
            progress.end_unit()
    imp_df = pd.concat(importance, ignore_index=True) if importance else pd.DataFrame()
    return pd.concat(frames, ignore_index=True), imp_df
