"""Step 2 - aggregate HPO terms into expert-defined symptom-group features.

The grouping file has one column per symptom group; the header is the German
questionnaire item (e.g. ``"5.1) Hat die betroffene Person eine ..."``) and the
cells are the HPO terms of that group. Each group becomes one binary feature
(1 = at least one term of the group is present). Groups may overlap: parent
groups (e.g. 5) contain the terms of their sub-groups (5.1-5.6).

Features are named ``q<number>_<short name>`` (e.g. ``q01_family_history``) so
that they can be used in the configuration, results and the app.
"""

import logging
import re

import pandas as pd

from leukoexpert.preprocessing import flow_row

logger = logging.getLogger(__name__)

META_COLUMNS = ["patient_id", "station", "diagnosis", "sex", "year_after_symp_onset"]

# questionnaire number -> (short name, English label) # original in German
FEATURE_NAMES = {
    "q01": ("family_history", "Family history"), # of neurological or dementing disease
    "q02": ("cognitive_disorder", "Cognitive disorder"),
    "q03": ("cerebral_disorder", "Specific cerebral disorder syndromes"), # (apraxia, aphasia, agnosia)
    "q04": ("seizures", "Epileptic seizures"),
    "q05": ("cranial_nerve_disorder", "Cranial nerve disorder"),
    "q05_1": ("eye_movement_disorder", "Eye movement disorder"),
    "q05_2": ("visual_impairment", "Visual impairment"),
    "q05_3": ("olfactory_disorder", "Olfactory disorder"),
    "q05_4": ("hearing_impairment", "Hearing impairment"),
    "q05_5": ("dysphagia", "Dysphagia"),
    "q05_6": ("dysarthria", "Dysarthria"),
    "q06": ("polyneuropathy", "Polyneuropathy"),
    "q06_1": ("symmetric_polyneuropathy", "Symmetric polyneuropathy"),
    "q07": ("autonomic_disorder", "Autonomic nervous system disorder"),
    "q07_1": ("bladder_dysfunction", "Bladder emptying disorder"),
    "q07_2": ("bowel_dysfunction", "Bowel dysfunction"),
    "q07_3": ("sexual_dysfunction", "Sexual dysfunction"),
    "q08": ("cerebellar_dysfunction", "Cerebellar dysfunction"), # (ataxia, dysmetria, tremor)
    "q09": ("dystonia", "Dystonia"),
    "q10": ("spasticity", "Spasticity"),
    "q10_1": ("hemiplegia", "Hemiplegia / Hemiparesis"),
    "q10_2": ("tetraplegia", "Tetraplegia / Tetraparesis"),
    "q10_3": ("paraplegia", "Paraplegia / Paraparesis"),
    "q10_4": ("pyramidal_signs", "Positive pyramidal tract signs"),
    "q11": ("gait_disorder_falls", "Spastic and/or ataxic gait disorder"),
    "q12": ("parkinsonism", "Signs of a Parkinson's syndrome"),
    "q13_1": ("gonadal_dysfunction", "Gonadal dysfunction"),
    "q13_2": ("dental_abnormalities", "Dental abnormalities"),
    "q13_3": ("childhood_cataract", "Early-childhood cataract"),
    "q13_4": ("skin_changes", "Skin changes"),
    "q13_5": ("internal_organ_involvement", "Involvement of internal organs"),
    "q13_6": ("skeletal_changes", "Skeletal changes"),
    "q13_7": ("muscle_changes", "Muscle changes"),
    "q13_8": ("adrenal_insufficiency", "Adrenal insufficiency"),
    "q14_1": ("chronic_progressive", "Chronic progressive disease"),
    "q14_2": ("nonprogressive_or_relapsing", "Non-progressive or relapsing-remitting"), # disease
    "q15": ("fatigue", "Fatigue"),
    "q16": ("headache", "Frequent headaches"),
}


def load_groups(path: str) -> list:
    """Read the grouping file into a list of feature definitions.

    Returns:
        One dict per group with ``feature`` (column name), ``question_de`` (original
        header), ``label_en`` and ``terms`` (set of HPO identifiers).
    """
    table = pd.read_csv(path)
    groups = []
    for header in table.columns:
        match = re.match(r"^(\d+)(?:\.(\d+))?\)", header.strip())
        if not match:
            raise ValueError(f"Cannot read the questionnaire number from header: {header!r}")
        number = f"q{int(match.group(1)):02d}" + (f"_{match.group(2)}" if match.group(2) else "")
        if number not in FEATURE_NAMES:
            logger.warning("No short name defined for %s; using the number only", number)
        short, label = FEATURE_NAMES.get(number, (None, header.strip()))
        groups.append({"feature": f"{number}_{short}" if short else number,
                       "question_de": header.strip(), "label_en": label,
                       "terms": set(table[header].dropna())})
    return groups


def feature_labels(groups: list) -> pd.DataFrame:
    """Table that explains every feature (name, English label, German item, #HPO terms)."""
    return pd.DataFrame([{"feature": g["feature"], "label_en": g["label_en"],
                          "question_de": g["question_de"], "n_hpo_terms": len(g["terms"])}
                         for g in groups])


def build_feature_table(records: pd.DataFrame, groups: list, station: str) -> tuple:
    """Convert included records into the modelling table of one station.

    Records of the same patient with an identical symptom-group profile are
    collapsed into one (the first is kept). Records without any symptom group
    are kept (an all-zero profile is a valid observation).

    Returns:
        ``(feature_table, flow_rows)``; columns are ``META_COLUMNS`` followed by
        one binary column per symptom group.
    """
    features = pd.DataFrame({
        g["feature"]: records["hpo_terms"].map(lambda t, s=g["terms"]: int(bool(s.intersection(t))))
        for g in groups})
    table = pd.concat([records[META_COLUMNS], features], axis=1)

    used = set().union(*(g["terms"] for g in groups))
    seen = set().union(*records["hpo_terms"])
    logger.info("[%s] %d distinct HPO terms in the data, %d belong to no symptom group "
                "(ignored); %d records have no symptom group (kept)", station, len(seen),
                len(seen - used), int((features.sum(axis=1) == 0).sum()))

    n_before = len(table)
    table = table.drop_duplicates(subset=["patient_id", *features.columns])
    flow = [flow_row(table, station, "identical profiles within patient collapsed")]
    logger.info("[%s] collapsed %d repeated identical profiles", station, n_before - len(table))
    return table.reset_index(drop=True), flow
