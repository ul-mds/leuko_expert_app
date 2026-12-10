"""Per-arm reports, Stage A -> B deltas, rare-case listing and arm comparison."""

import json
import logging
from pathlib import Path

import pandas as pd

from leukoexpert.importance import summarise_importance
from leukoexpert.metrics import METRIC_COLS, metrics_by, summarise_repeats
from leukoexpert.runner import RunConfig

logger = logging.getLogger(__name__)

STAGE_A, STAGE_B = "A_leipzig", "B_aachen_update"


def arm_dir(cfg: RunConfig, arm: str) -> Path:
    """Output folder of one arm (arms never share files)."""
    return Path(cfg.output_dir) / f"{arm}__{cfg.model}"


def _delta_tables(by_repeat: pd.DataFrame) -> tuple:
    keys = ["arm", "model", "repeat", "scope"]
    a = by_repeat[by_repeat["stage"] == STAGE_A][keys + METRIC_COLS]
    b = by_repeat[by_repeat["stage"] == STAGE_B][keys + METRIC_COLS]
    delta = a.merge(b, on=keys, suffixes=("_A", "_B"))
    for m in METRIC_COLS:
        delta[f"{m}_delta"] = delta[f"{m}_B"] - delta[f"{m}_A"]
    delta["is_loop_1"] = delta["repeat"] == 1
    cols = [c for c in delta.columns if c.endswith(("_A", "_B", "_delta"))]
    summary = delta.groupby(["arm", "model", "scope"])[cols].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    return delta, summary.reset_index()


def _log_loop1(delta: pd.DataFrame) -> None:
    cols = ["scope"] + [f"{m}_{s}" for m in ("roc_auc", "balanced_accuracy", "recall",
                                             "specificity") for s in ("A", "B", "delta")]
    logger.info("Loop 1 (repeat 1): Leipzig only (A) vs. + Aachen update (B)\n%s",
                delta[delta["repeat"] == 1][cols].round(3).to_string(index=False))


def _rare_cases(preds: pd.DataFrame, max_cases: int) -> pd.DataFrame:
    """Rows of LD cases at stations that have very few of them (e.g. Aachen)."""
    out = []
    for _, g in preds.groupby("station"):
        pos = g[g["y_true"] == 1]
        if 0 < pos["patient_id"].nunique() <= max_cases:
            out.append(pos)
    return pd.concat(out) if out else pd.DataFrame()


def save_arm_reports(preds: pd.DataFrame, cfg: RunConfig, arm: str,
                     importance: pd.DataFrame = None) -> None:
    """Write predictions, fold/repeat metrics, summary, deltas, rare cases, importance."""
    out = arm_dir(cfg, arm)
    out.mkdir(parents=True, exist_ok=True)
    base = ["arm", "model", "stage"]

    preds.round(5).to_csv(out / "predictions.csv", index=False)
    by_fold = metrics_by(preds, base + ["repeat", "fold"], cfg.min_class)
    by_repeat = metrics_by(preds, base + ["repeat"], cfg.min_class)
    summary = summarise_repeats(by_repeat)
    by_fold.round(4).to_csv(out / "metrics_by_fold.csv", index=False)
    by_repeat.round(4).to_csv(out / "metrics_by_repeat.csv", index=False)
    summary.round(4).to_csv(out / "summary.csv", index=False)

    rare = _rare_cases(preds, cfg.rare_case_max)
    if not rare.empty:
        rare.round(4).to_csv(out / "rare_cases.csv", index=False)
        logger.info("[%s] rare-class cases listed in rare_cases.csv (%d rows)", arm, len(rare))

    if STAGE_B in set(preds["stage"]):
        delta, delta_summary = _delta_tables(by_repeat)
        delta.round(4).to_csv(out / "delta_by_repeat.csv", index=False)
        delta_summary.round(4).to_csv(out / "delta_summary.csv", index=False)
        _log_loop1(delta)

    if importance is not None and not importance.empty:
        importance.round(5).to_csv(out / "feature_importance_by_fold.csv", index=False)
        imp_summary = summarise_importance(importance)
        imp_summary.round(5).to_csv(out / "feature_importance_summary.csv", index=False)
        top = imp_summary[imp_summary["scope"] == "pooled"].head(5)
        logger.info("[%s] top features (pooled, %s drop):\n%s", arm, cfg.importance_scoring,
                    top[["rank", "feature", "importance_mean", "importance_std"]]
                    .round(4).to_string(index=False))

    (out / "run_config.json").write_text(json.dumps(
        {"arm": arm, "model": cfg.model, "params": cfg.model_params,
         "n_repeats": cfg.n_repeats, "n_folds": cfg.n_folds, "criterion": cfg.criterion,
         "min_class": cfg.min_class, "random_state": cfg.random_state,
         "excluded_features": list(cfg.excluded_features), "analysis": cfg.extra},
        indent=2, default=str))
    logger.info("[%s] reports saved to %s", arm, out)


def build_comparison(arms: list, cfg: RunConfig) -> None:
    """Compare finished arms (final stage of each) and rank them."""
    frames = []
    for arm in arms:
        path = arm_dir(cfg, arm) / "metrics_by_repeat.csv"
        if not path.exists():
            logger.warning("No results for arm %s, skipped in comparison", arm)
            continue
        df = pd.read_csv(path)
        final = STAGE_B if arm.startswith("sequential") else "final"
        frames.append(df[df["stage"] == final])
    if not frames:
        return
    summary = summarise_repeats(pd.concat(frames, ignore_index=True))

    out = Path(cfg.output_dir) / f"comparison__{cfg.model}"
    out.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(out / "comparison_summary.csv", index=False)

    pm = f"{cfg.primary_metric}_mean"
    ranking = (summary[summary["scope"] == "pooled"]
               .sort_values(pm, ascending=False)
               [["arm", pm, f"{cfg.primary_metric}_std", "roc_auc_mean",
                 "recall_mean", "specificity_mean", "precision_mean"]])
    ranking.round(4).to_csv(out / "ranking_pooled.csv", index=False)
    logger.info("Arm ranking (pooled, %s):\n%s", cfg.primary_metric,
                ranking.round(3).to_string(index=False))
    logger.info("Comparison saved to %s", out)
