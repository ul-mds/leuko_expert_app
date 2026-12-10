"""Step 1 - load raw station profiles and apply record-level inclusion criteria.

One raw record is one HPO profile of a patient at one visit. Every inclusion step
is counted (records and patients per diagnosis), which gives the cohort flow
table written to ``data/processed/cohort_flow.csv``.
"""

import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)

DIAGNOSIS_CODES = {2: 1, 4: 0}   # raw code 2 = LD -> 1, raw code 4 = MS -> 0
RECORD_COLUMNS = ["patient_id", "station", "diagnosis", "sex",
                  "year_after_symp_onset", "hpo_terms"]


def parse_hpo_terms(raw) -> list:
    """Parse a raw HPO list into sorted unique ``HP:XXXXXXX`` identifiers.

    The raw lists mix formats. The digits of every token are read as the HPO
    number, so ``'HP:0001257'``, ``'HP0001257'`` and the numeric ``1257.0`` all
    become ``HP:0001257``. Tokens without digits (``nan``, empty) are ignored.
    """
    terms = set()
    for token in str(raw).strip().strip("[]").split(","):
        digits = re.search(r"\d+", token)
        if digits:
            terms.add(f"HP:{digits.group(0).zfill(7)}")
    return sorted(terms)


def flow_row(df: pd.DataFrame, station: str, step: str) -> dict:
    """Record and patient counts at one inclusion step."""
    patients = df.drop_duplicates("patient_id")
    return {"station": station, "step": step, "records": len(df),
            "patients": len(patients),
            "patients_ld": int((patients["diagnosis"] == 1).sum()),
            "patients_ms": int((patients["diagnosis"] == 0).sum())}


def load_raw(path: str, station: str) -> pd.DataFrame:
    """Read a raw station CSV into one table of records.

    Patient IDs are prefixed with the station, because the numeric IDs of the
    stations overlap. Diagnoses are mapped to 1 = LD and 0 = MS.
    """
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "patient_id": station + "_" + raw["record_id_custom_nr"].astype(str),
        "station": station,
        "diagnosis": raw["diagnosis"].map(DIAGNOSIS_CODES),
        "sex": raw["sex"],
        "year_after_symp_onset": raw["year_after_symp_onset"],
        "hpo_terms": raw["hpo"].map(parse_hpo_terms),
    })
    return df[RECORD_COLUMNS]


def apply_inclusion_criteria(df: pd.DataFrame, station: str,
                             exclude_unknown_onset: bool) -> tuple:
    """Apply the record-level inclusion criteria and count every step.

    Criteria, in order:
        1. diagnosis is LD or MS,
        2. at least one valid HPO term,
        3. the record is not from before symptom onset (``year_after_symp_onset`` >= 0),
        4. optional: the onset year is known.

    Args:
        df: Records from ``load_raw``.
        station: Station name (for the flow table).
        exclude_unknown_onset: Drop records whose onset year is missing.

    Returns:
        ``(included_records, flow_rows)``.
    """
    flow = [flow_row(df, station, "raw records")]

    df = df[df["diagnosis"].notna()].astype({"diagnosis": int})
    flow.append(flow_row(df, station, "diagnosis LD or MS"))

    df = df[df["hpo_terms"].map(len) > 0]
    flow.append(flow_row(df, station, "at least one HPO term"))

    df = df[~(df["year_after_symp_onset"] < 0)]
    flow.append(flow_row(df, station, "not before symptom onset"))

    if exclude_unknown_onset:
        df = df[df["year_after_symp_onset"].notna()]
        flow.append(flow_row(df, station, "onset year known"))
    return df, flow
