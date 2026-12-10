"""Final-training stage: train the chosen strategy on ALL data and export the model.

Only the federated strategy is supported, because it is the one that keeps
patient-level data at the stations (sites share gradient/Hessian sums or model
updates). The stage:

1. trains the global model on every site's complete development data,
2. sets the decision threshold from the out-of-fold predictions of the
   cross-validation of the same strategy (each station contributes only count
   grids; the final model is never tuned on its own training data),
3. exports the model as a portable JSON specification and as ONNX (app),
4. verifies that JSON-based and ONNX predictions reproduce the trained model,
5. writes coefficients, cross-validated performance and feature importance.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from leukoexpert.arms import federated
from leukoexpert.arms.base import FoldContext
from leukoexpert.importance import importance_table
from leukoexpert.learners import build_learner, sigmoid
from leukoexpert.progress import Progress
from leukoexpert.reporting import arm_dir
from leukoexpert.runner import RunConfig
from leukoexpert.splits import SiteFold, Split
from leukoexpert.thresholds import count_grid, select_threshold

logger = logging.getLogger(__name__)

SCORE_NOTE = ("Training used class-balanced weights, so the score is a risk score "
              "to be compared with the threshold, not a calibrated probability of LD.")


def final_dir(cfg: RunConfig, arm: str) -> Path:
    """Output folder of the final model."""
    return Path(cfg.output_dir) / f"final_model__{arm}__{cfg.model}"


def _full_sites(stations: dict, features: list, cfg: RunConfig) -> dict:
    """Each site's complete data as its ``train`` partition (no validation/test)."""
    empty = Split(np.zeros((0, len(features)), dtype=np.float32), np.zeros(0, dtype=int),
                  np.array([]))
    sites = {}
    for name, df in stations.items():
        full = Split(df[features].to_numpy(dtype=np.float32),
                     df[cfg.target_col].to_numpy(dtype=int),
                     df[cfg.id_col].astype(str).to_numpy())
        sites[name] = SiteFold(name, full, empty, empty)
    return sites


def _oof_threshold(cfg: RunConfig, arm: str) -> tuple:
    """Threshold from summed count grids of the strategy's out-of-fold predictions."""
    path = arm_dir(cfg, arm) / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run cross-validation for arm "
                                f"'{arm}' first (RUN_CROSS_VALIDATION = True).")
    preds = pd.read_csv(path)
    preds = preds[preds["stage"] == "final"]
    total = sum(count_grid(g["y_true"].to_numpy(), g["score"].to_numpy())
                for _, g in preds.groupby("station"))  # one count grid per station, summed
    return select_threshold(total, cfg.criterion), len(preds)


def _parameters(model: str, learner, state: np.ndarray, features: list) -> tuple:
    """Portable parameters of the fitted model as ``(model_type, dict)``."""
    if model == "logreg":
        return "logistic_regression", {
            "intercept": float(state[0]), "coefficients": state[1:].tolist(),
            "formula": "score = sigmoid(intercept + sum_i coefficient_i * x_i)"}
    w1, b1, w2, b2 = learner._unpack(state)
    return "mlp", {"hidden_units": int(w1.shape[1]), "activation": "relu",
                   "W1": w1.tolist(), "b1": b1.tolist(), "W2": w2.tolist(),
                   "b2": float(b2),
                   "formula": "score = sigmoid(relu(x @ W1 + b1) @ W2 + b2)"}


def _spec_predict(spec: dict, X: np.ndarray) -> np.ndarray:
    """Independent re-implementation of the model from the JSON spec only."""
    p = spec["parameters"]
    if spec["model_type"] == "logistic_regression":
        return sigmoid(p["intercept"] + X @ np.asarray(p["coefficients"]))
    hidden = np.maximum(X @ np.asarray(p["W1"]) + np.asarray(p["b1"]), 0.0)
    return sigmoid(hidden @ np.asarray(p["W2"]) + p["b2"])


def _build_onnx(spec: dict):
    """ONNX graph (opset 13, IR 8) with outputs ``probability`` and ``label``."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    p, d = spec["parameters"], len(spec["feature_names"])
    inits, nodes = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name))

    if spec["model_type"] == "logistic_regression":
        const("coef", np.asarray(p["coefficients"]).reshape(d, 1))
        const("intercept", [p["intercept"]])
        nodes += [helper.make_node("MatMul", ["float_input", "coef"], ["z0"]),
                  helper.make_node("Add", ["z0", "intercept"], ["z"])]
    else:
        const("W1", p["W1"])
        const("b1", p["b1"])
        const("W2", np.asarray(p["W2"]).reshape(-1, 1))
        const("b2", [p["b2"]])
        nodes += [helper.make_node("MatMul", ["float_input", "W1"], ["a0"]),
                  helper.make_node("Add", ["a0", "b1"], ["a1"]),
                  helper.make_node("Relu", ["a1"], ["h"]),
                  helper.make_node("MatMul", ["h", "W2"], ["z0"]),
                  helper.make_node("Add", ["z0", "b2"], ["z"])]
    const("threshold", [spec["threshold"]])
    nodes += [helper.make_node("Sigmoid", ["z"], ["probability"]),
              helper.make_node("Less", ["probability", "threshold"], ["below"]),
              helper.make_node("Not", ["below"], ["at_or_above"]),
              helper.make_node("Cast", ["at_or_above"], ["label"], to=TensorProto.INT64)]
    graph = helper.make_graph(
        nodes, "leukoexpert_ld_vs_ms",
        [helper.make_tensor_value_info("float_input", TensorProto.FLOAT, [None, d])],
        [helper.make_tensor_value_info("probability", TensorProto.FLOAT, [None, 1]),
         helper.make_tensor_value_info("label", TensorProto.INT64, [None, 1])],
        initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)],
                              producer_name="leukoexpert")
    model.ir_version = 8   # readable by older mobile ONNX runtimes
    onnx.checker.check_model(model)
    return model


def _verify(spec: dict, onnx_path: Path, learner, state, X: np.ndarray) -> None:
    """Check that trained model, JSON spec and ONNX file give the same scores."""
    ref = learner.predict_proba(state, X)
    diff_json = float(np.abs(_spec_predict(spec, X.astype(np.float64)) - ref).max())
    logger.info("[final] check JSON spec vs trained model: max |diff| = %.2e", diff_json)
    if diff_json > 1e-5:
        raise RuntimeError("JSON specification does not reproduce the trained model")
    if onnx_path is None:
        return
    try:
        import onnxruntime as ort
    except ImportError:
        logger.warning("[final] onnxruntime not installed: ONNX file written but not verified "
                       "(pip install onnxruntime)")
        return
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    prob, label = session.run(None, {"float_input": X.astype(np.float32)})
    diff_onnx = float(np.abs(prob[:, 0] - ref).max())
    agree = float((label[:, 0] == (ref >= spec["threshold"]).astype(int)).mean())
    logger.info("[final] check ONNX vs trained model: max |diff| = %.2e, label agreement = %.4f",
                diff_onnx, agree)
    if diff_onnx > 1e-4:
        raise RuntimeError("ONNX model does not reproduce the trained model")


def run_final_training(stations: dict, features: list, cfg: RunConfig, arm: str = "federated",
                       export_onnx: bool = True, compute_importance: bool = True,
                       round_log_every: int = 5) -> Path:
    """Train the final model on all data and write the deployment package.

    Args:
        stations: ``{station: processed feature table}`` with identical columns.
        features: Feature names in model input order.
        cfg: Run configuration.
        arm: Learning strategy; only ``"federated"`` is supported.
        export_onnx: Also write ``final_model.onnx`` (needs the ``onnx`` package).
        compute_importance: Permutation importance of the final model.
        round_log_every: Print every n-th federated round.

    Returns:
        Output directory of the final model.
    """
    if arm != "federated":
        raise ValueError("Final training supports only the federated strategy, which "
                         "keeps patient-level data at the stations.")
    out = final_dir(cfg, arm)
    out.mkdir(parents=True, exist_ok=True)
    logger.info("===== FINAL TRAINING | strategy %s | model %s =====", arm, cfg.model)

    sites = _full_sites(stations, features, cfg)
    n_rows = {n: len(s.train.y) for n, s in sites.items()}
    n_ld = {n: int(s.train.y.sum()) for n, s in sites.items()}
    logger.info("[final] step 1/5: federated training on all data %s (LD per site: %s)",
                n_rows, n_ld)
    learner = build_learner(cfg.model, cfg.model_params, cfg.random_state)
    ctx = FoldContext(arm=arm, model=cfg.model, learner=learner, sites=sites,
                      params=cfg.model_params, criterion=cfg.criterion,
                      progress=Progress(1, round_log_every))
    state = federated.fit_global(ctx)

    logger.info("[final] step 2/5: decision threshold from out-of-fold predictions")
    threshold, n_oof = _oof_threshold(cfg, arm)
    logger.info("[final] threshold (%s) = %.2f from %d out-of-fold predictions",
                cfg.criterion, threshold, n_oof)

    logger.info("[final] step 3/5: exporting model")
    model_type, parameters = _parameters(cfg.model, learner, state, features)
    spec = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "task": "LD versus MS classification from binary symptom groups",
        "model_type": model_type, "training_strategy": arm,
        "feature_names": features,
        "input_encoding": "each feature is 0 or 1 (symptom group present = 1), "
                          "supplied in the order of feature_names",
        "label_mapping": {"0": "MS", "1": "LD"},
        "decision_rule": "LD if score >= threshold, otherwise MS",
        "threshold": threshold, "threshold_criterion": cfg.criterion,
        "threshold_source": f"{n_oof} out-of-fold predictions of the cross-validated "
                            f"'{arm}' strategy",
        "score_note": SCORE_NOTE, "parameters": parameters,
        "training_summary": {"n_rows_per_site": n_rows, "n_ld_per_site": n_ld,
                             "hyperparameters": cfg.model_params,
                             "excluded_features": list(cfg.excluded_features)},
    }
    (out / "final_model.json").write_text(json.dumps(spec, indent=2))

    onnx_path = None
    if export_onnx:
        try:
            import onnx
            onnx_path = out / "final_model.onnx"
            onnx.save(_build_onnx(spec), str(onnx_path))
        except ImportError:
            logger.warning("[final] package 'onnx' not installed: ONNX export skipped "
                           "(pip install onnx); JSON specification was written")
    X_all = np.vstack([s.train.X for s in sites.values()])
    _verify(spec, onnx_path, learner, state, X_all)

    if model_type == "logistic_regression":
        coef = np.asarray(parameters["coefficients"])
        (pd.DataFrame({"feature": features, "coefficient": coef, "odds_ratio": np.exp(coef)})
         .sort_values("coefficient", key=np.abs, ascending=False)
         .round(5).to_csv(out / "coefficients.csv", index=False))

    logger.info("[final] step 4/5: cross-validated performance of the strategy")
    summary_path = arm_dir(cfg, arm) / "summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path)
        summary[summary["stage"] == "final"].to_csv(out / "cv_performance.csv", index=False)

    logger.info("[final] step 5/5: feature importance")
    cv_imp = arm_dir(cfg, arm) / "feature_importance_summary.csv"
    if cv_imp.exists():   # primary: held-out folds of the cross-validation
        pd.read_csv(cv_imp).to_csv(out / "feature_importance_cv_heldout.csv", index=False)
    else:
        logger.warning("[final] no cross-validated importance found (enable COMPUTE_IMPORTANCE "
                       "or FINAL_IMPORTANCE and run cross-validation for '%s')", arm)
    if compute_importance:   # secondary: final model on its own development data (optimistic)
        imp = importance_table(learner, state, {n: s.train for n, s in sites.items()},
                               features, cfg.n_permutations, cfg.random_state,
                               cfg.importance_scoring, cfg.min_class)
        imp["rank"] = imp.groupby("scope")["importance_mean"].rank(ascending=False,
                                                                   method="first").astype(int)
        imp.sort_values(["scope", "rank"]).round(5).to_csv(
            out / "feature_importance_final_model_apparent.csv", index=False)

    sex_cols = [f for f in features if f.startswith("sex_")]
    sex_note = (f"Sex is an input (one-hot coded: {sex_cols}; missing sex = all zero)."
                if sex_cols else "Sex is not an input.")
    (out / "MODEL_CARD.md").write_text(
        f"# LD vs MS classifier ({model_type}, {arm} training)\n\n"
        f"- Input: {len(features)} binary symptom groups, order in `final_model.json` "
        f"(`feature_names`). {sex_note}\n"
        f"- Output: `probability` (risk score) and `label` (1 = LD, 0 = MS) in "
        f"`final_model.onnx`; the same rule is in `final_model.json`.\n"
        f"- Decision threshold: {threshold:.2f} ({cfg.criterion}, from out-of-fold "
        f"predictions).\n"
        f"- {SCORE_NOTE}\n"
        f"- Training data: {n_rows} records per site, {n_ld} LD records per site. "
        f"Aachen contributes very few LD cases, so LD behaviour is learned mainly from "
        f"Leipzig.\n"
        f"- Performance estimates are the cross-validated results in `cv_performance.csv`; "
        f"the final model was trained on all data and has no independent test set.\n")
    logger.info("[final] model package written to %s", out)
    return out
