"""LeukoExpert: LD versus MS classification from HPO symptom groups.

Pipeline: raw profiles -> inclusion criteria -> symptom-group features ->
cross-validated comparison of learning strategies -> final federated model.

Run from the repository root:  python main.py
All settings are in the CONFIGURATION block below.
"""

import logging
from pathlib import Path

import pandas as pd

from leukoexpert.arms import ARM_REGISTRY
from leukoexpert.final import run_final_training
from leukoexpert.grouping import build_feature_table, feature_labels, load_groups
from leukoexpert.preprocessing import apply_inclusion_criteria, load_raw
from leukoexpert.progress import Progress
from leukoexpert.reporting import build_comparison, save_arm_reports
from leukoexpert.runner import (RunConfig, add_sex_features, check_excluded_features,
                                feature_columns, run_arm)

# =============================================================================
# CONFIGURATION
# =============================================================================
# --- Data ---------------------------------------------------------------------
INPUT_FILES = {
    "leipzig": "data/input/PHT_Data_2026/HPO_Profiles_Leipzig.csv",
    "aachen": "data/input/PHT_Data_2026/HPO_Profiles_Aachen.csv",
}
GROUPING_FILE = "data/input/Grouping_Medical_Data/HPO_Symptom_Groups.csv"
PROCESSED_DIR = "data/processed"
OUTPUT_DIR = "output"

RUN_PREPROCESSING = True          # False: reuse the files in PROCESSED_DIR
EXCLUDE_UNKNOWN_ONSET = True      # True: records without onset year are excluded (see README)

# --- Features inclusion/exclusion (Only for sensitivity analysis) -------------
INCLUDE_SEX = False               # True: add sex as one-hot features (sex_1, sex_2)
EXCLUDED_FEATURES = ()            # sensitivity analysis, e.g. ("q01_family_history",)
ANALYSIS_TAG = ""                 # e.g. "no_family_history": writes to output_<tag>/

# --- Learning strategies (arms) and model -------------------------------------
#   local_leipzig        Leipzig-only baseline
#   sequential_finetune  Leipzig -> Aachen, plain fine-tuning
#   sequential_prox      Leipzig -> Aachen, proximal fine-tuning
#   federated            federated learning (logreg: exact; mlp: FedAvg/FedProx)
ARMS_TO_RUN = ["local_leipzig", "sequential_finetune", "sequential_prox",
               "federated"]
ACTIVE_MODEL = "logreg"           # logreg | mlp

# --- Evaluation ---------------------------------------------------------------
N_REPEATS = 10                    # repeats of the k-fold scheme
N_FOLDS = 5                       # patient-level test folds per repeat
VAL_FOLDS = 5                     # 1/VAL_FOLDS of each training set tunes the threshold
RANDOM_STATE = 42
THRESHOLD_CRITERION = "youden"    # youden | gmean | mcc | f1 | pr_breakeven
MIN_CLASS_FOR_METRIC = 10         # fewer samples of a class -> metric not estimable
RARE_CASE_MAX = 5                 # list LD cases individually if a station has <= this many
PRIMARY_METRIC = "balanced_accuracy"   # ranks the arms (pooled scope)
ROUND_LOG_EVERY = 5               # print every n-th communication round

# --- Permutation feature importance -----------------------------------------------
COMPUTE_IMPORTANCE = True         # True: for the arms in IMPORTANCE_ARMS
IMPORTANCE_ARMS = None            # None = every arm that is run, or e.g. ["federated"]
N_PERMUTATIONS = 30               # shuffles per feature and fold run
IMPORTANCE_SCORING = "roc_auc"    # roc_auc | log_loss

# --- Final model --------------------------------------------------------------
RUN_CROSS_VALIDATION = True       # False: reuse existing results of FINAL_ARM
RUN_FINAL_TRAINING = True
FINAL_ARM = "federated"           # only the federated strategy keeps data at the sites
EXPORT_ONNX = True                # needs the onnx package (the JSON model is always written)
FINAL_IMPORTANCE = True           # importance for the final strategy and model

# --- Model parameters (not tuned) --------------------------------------------- 
# --- Budgets: Newton iterations (logreg) or epochs (mlp) ----------------------
MODEL_PARAMS = {
    "logreg": {
        "l2": 1.0, "max_iter": 25,    # initial training
        "update_budget": 3,           # sequential stage B: Newton steps on Aachen
        "prox_mu": 20.0,              # sequential_prox: anchor strength to the stage-A model
        "fed_rounds": 25,             # federated Newton rounds (stops early on convergence)
    },
    "mlp": {
        "hidden": 16, "lr": 0.01, "l2": 1e-3, "batch_size": 32, "epochs": 100,
        "update_budget": 10,          # sequential stage B: epochs on Aachen
        "prox_mu": 1.0,
        "fed_rounds": 30,             # FedAvg rounds
        "fed_local_budget": 2,        # local epochs per round
        "fed_mu": 0.0,                # > 0 turns FedAvg into FedProx
    },
}
# =============================================================================

logger = logging.getLogger("leukoexpert")


def prepare_data() -> dict:
    """Steps 1 and 2: raw profiles -> modelling table per station.

    Writes ``features_<station>.csv``, ``cohort_flow.csv`` and ``feature_labels.csv``
    to PROCESSED_DIR and returns ``{station: path}``.
    """
    out = Path(PROCESSED_DIR)
    paths = {s: out / f"features_{s}.csv" for s in INPUT_FILES}
    if not RUN_PREPROCESSING:
        logger.info("RUN_PREPROCESSING=False: reusing %s", PROCESSED_DIR)
        return paths

    out.mkdir(parents=True, exist_ok=True)
    groups = load_groups(GROUPING_FILE)
    flow = []
    for station, raw_path in INPUT_FILES.items():
        records, steps = apply_inclusion_criteria(load_raw(raw_path, station), station,
                                                  EXCLUDE_UNKNOWN_ONSET)
        table, group_steps = build_feature_table(records, groups, station)
        table.to_csv(paths[station], index=False)
        flow += steps + group_steps
    flow = pd.DataFrame(flow)
    flow.to_csv(out / "cohort_flow.csv", index=False)
    feature_labels(groups).to_csv(out / "feature_labels.csv", index=False)
    logger.info("Cohort flow:\n%s", flow.to_string(index=False))
    return paths


def main() -> None:
    """Run cross-validation of all configured arms, then the final-training stage."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    unknown = [a for a in ARMS_TO_RUN if a not in ARM_REGISTRY]
    if unknown:
        raise KeyError(f"Unknown arms {unknown}. Available: {sorted(ARM_REGISTRY)}")

    arms = list(ARMS_TO_RUN) if RUN_CROSS_VALIDATION else []
    if RUN_CROSS_VALIDATION and RUN_FINAL_TRAINING and FINAL_ARM not in arms:
        arms.append(FINAL_ARM)
        logger.info("Added %s to the arms: its cross-validation sets the final threshold",
                    FINAL_ARM)

    importance_arms = ()
    if COMPUTE_IMPORTANCE:
        importance_arms = tuple(arms if IMPORTANCE_ARMS is None else IMPORTANCE_ARMS)
    final_importance = RUN_FINAL_TRAINING and FINAL_IMPORTANCE
    if final_importance and FINAL_ARM not in importance_arms:
        importance_arms += (FINAL_ARM,)

    cfg = RunConfig(
        model=ACTIVE_MODEL, model_params=MODEL_PARAMS[ACTIVE_MODEL],
        n_repeats=N_REPEATS, n_folds=N_FOLDS, val_folds=VAL_FOLDS,
        criterion=THRESHOLD_CRITERION, min_class=MIN_CLASS_FOR_METRIC,
        random_state=RANDOM_STATE, id_col="patient_id", target_col="diagnosis",
        excluded_features=EXCLUDED_FEATURES, rare_case_max=RARE_CASE_MAX,
        primary_metric=PRIMARY_METRIC,
        output_dir=OUTPUT_DIR + (f"_{ANALYSIS_TAG}" if ANALYSIS_TAG else ""),
        compute_importance=COMPUTE_IMPORTANCE or final_importance,
        importance_arms=importance_arms, n_permutations=N_PERMUTATIONS,
        importance_scoring=IMPORTANCE_SCORING)

    paths = prepare_data()
    stations = {name: pd.read_csv(path) for name, path in paths.items()}
    if INCLUDE_SEX:
        stations = add_sex_features(stations)
    check_excluded_features(stations, cfg)
    features = feature_columns(stations["leipzig"], cfg)
    cfg.extra = {"include_sex": INCLUDE_SEX, "analysis_tag": ANALYSIS_TAG, "features": features}
    logger.info("Model=%s | arms=%s | %d repeats x %d folds | %d features | excluded: %s | "
                "sex included: %s | output: %s", cfg.model, arms, N_REPEATS, N_FOLDS,
                len(features), list(EXCLUDED_FEATURES) or "none", INCLUDE_SEX, cfg.output_dir)

    progress = Progress(max(len(arms), 1) * N_REPEATS * N_FOLDS, ROUND_LOG_EVERY)
    for arm in arms:
        preds, importance = run_arm(arm, stations, cfg, progress)
        save_arm_reports(preds, cfg, arm, importance)
    if arms:
        build_comparison(arms, cfg)

    if RUN_FINAL_TRAINING:
        run_final_training(stations, features, cfg, FINAL_ARM, EXPORT_ONNX,
                           compute_importance=final_importance,
                           round_log_every=ROUND_LOG_EVERY)
    logger.info("All done.")


if __name__ == "__main__":
    main()
