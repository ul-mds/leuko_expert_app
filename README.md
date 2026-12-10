# LeukoExpert

Classification of leukodystrophy (LD) versus multiple sclerosis (MS) from expert-defined
HPO symptom groups, comparing learning strategies across two centres (Leipzig, Aachen)
without moving patient-level data between them, and exporting a final model for a mobile app.

## Pipeline

1. **Preprocessing** (`leukoexpert/preprocessing.py`): reads the raw HPO profiles of each
   station and applies the inclusion criteria (see below). Every step is counted in a cohort flow table.
2. **Grouping** (`leukoexpert/grouping.py`): turns HPO terms into binary symptom-group
   features using the expert grouping file.
3. **Comparison of learning strategies** (`leukoexpert/arms/`): repeated patient-level
   cross-validation of
   - `local_leipzig`: Leipzig-only baseline
   - `sequential_finetune`, `sequential_prox`: Leipzig model updated at Aachen
   - `federated`: federated learning (logistic regression: exact federated Newton; MLP: FedAvg/FedProx)
4. **Final model** (`leukoexpert/final.py`): federated training on all data, decision threshold
   from out-of-fold predictions, export as JSON and ONNX, permutation feature importance.

Models are small NumPy implementations of L2-regularised logistic regression and an MLP,
so that sequential updates and federated aggregation work with one-class sites.

## Installation

Python 3.10 or newer.

```
pip install -r requirements.txt
```

## Data

Patient-level data are **not** part of this repository. Place the input files at:

```
data/input/pht_data_2026/profiles_hpo_leipzig.csv
data/input/pht_data_2026/profiles_hpo_aachen.csv
data/input/grouping_and_medical_relevance_files/HPO_Symptom_Groups.csv
```

Each profile file has one row per patient visit with the columns `record_id_custom_nr`,
`diagnosis` (2 = LD, 4 = MS), `sex`, `year_after_symp_onset` and `hpo` (list of HPO terms).
In the grouping file every column is one symptom group (header = questionnaire item
with its number) and the cells are its HPO terms. Groups may overlap (parent groups contain
the terms of their sub-groups).

## Usage

```
python main.py
```

All settings are in the configuration block at the top of `main.py`. A typical workflow:

1. **Compare strategies.** Set `RUN_FINAL_TRAINING = False`, `COMPUTE_IMPORTANCE = True`,
   `IMPORTANCE_ARMS = ["federated"]` and run. Read `results/comparison__logreg/ranking_pooled.csv`.
2. **Train the final model.** Set `RUN_CROSS_VALIDATION = False`, `RUN_PREPROCESSING = False`,
   `RUN_FINAL_TRAINING = True` and run again. The final stage reuses the cross-validation results
   of step 1, so keep all other settings unchanged.

Or do both in one run with the defaults (`RUN_CROSS_VALIDATION = True`, `RUN_FINAL_TRAINING = True`).

| Setting | Purpose |
|---|---|
| `EXCLUDE_UNKNOWN_ONSET` | Exclude records without onset year (see inclusion criteria) |
| `INCLUDE_SEX` | Add sex as one-hot features (excluded by default) |
| `EXCLUDED_FEATURES` | Drop features for a sensitivity analysis, e.g. `("q01_family_history",)`; names are listed in `data/processed/feature_labels.csv` |
| `ANALYSIS_TAG` | Writes results to `results_<tag>/` so that the main analysis is not overwritten |
| `ARMS_TO_RUN`, `ACTIVE_MODEL` | Strategies to compare and the model (`logreg` or `mlp`) |
| `N_REPEATS`, `N_FOLDS` | Repeats and folds of the cross-validation |
| `THRESHOLD_CRITERION` | `youden`, `gmean`, `mcc`, `f1` or `pr_breakeven` |

## Inclusion criteria

Applied per record, in this order (counts in `data/processed/cohort_flow.csv`):

1. diagnosis is LD or MS,
2. at least one valid HPO term (empty lists are excluded),
3. the record is not from before symptom onset (`year_after_symp_onset` >= 0),
4. the onset year is known (`EXCLUDE_UNKNOWN_ONSET = True`).

Repeated records of a patient with an identical symptom-group profile are collapsed into one.
HPO terms in the raw lists may be written as `HP:0001257`, `HP0001257` or the number `1257.0`;
all are read as `HP:0001257`. Patient IDs are prefixed with the station.

## Evaluation

- Patient-level cross-validation (`N_REPEATS` x `N_FOLDS`); all strategies use identical folds.
- The decision threshold is tuned on a validation part of each training set from summed
  confusion-count grids (each site shares only counts), not on test data.
- Metrics are reported per station (`leipzig`, `aachen`) and `pooled`. Metrics that need a
  class with fewer than `MIN_CLASS_FOR_METRIC` samples are reported as not estimable (NaN);
  Aachen has a single LD patient, so its recall and AUROC are not estimable.
- Standard deviations are across repeats of the same patients; they reflect random
  partitioning, not sampling variability. Do not use them for significance tests.
- Permutation importance: mean decrease in AUROC when a feature is shuffled on held-out data.

## Outputs

```
data/processed/            features_<station>.csv, cohort_flow.csv, feature_labels.csv
results/<arm>__<model>/    summary.csv (main result), metrics_by_*.csv, predictions.csv,
                           rare_cases.csv, feature_importance_*.csv, run_config.json
results/comparison__<model>/   ranking_pooled.csv, comparison_summary.csv
results/final_model__federated__<model>/
                           final_model.json, final_model.onnx, coefficients.csv,
                           cv_performance.csv, feature_importance_*.csv, MODEL_CARD.md
```

`predictions.csv` and `rare_cases.csv` contain patient-level rows. `data/processed/`
and `results*/` are excluded by `.gitignore`; share only aggregate tables.

## Limitations

- The federated procedures are simulated on one machine; data of both stations are loaded
  together, but enter training only through the aggregates or updates a real federation would share.
- The final model's score is a risk score, not a calibrated probability (class-balanced training).
- Performance of the final model is the cross-validated estimate; there is no independent test set.

## License and citation

To be added.
