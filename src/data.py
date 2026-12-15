"""The single dataset builder — the one place every modeling decision is made.

`build_splits()` reads `data/candidate_detail.parquet` and writes three files:

    data/train.parquet        fits the encoders, PCA, medians and the classifier
    data/validation.parquet   early stopping only; never fits a transform
    data/test.parquet         held out; touched only at evaluation

Each carries the canonical example schema:

    candidate_id        : str        opaque drug key + indication slug, e.g. `d00042__lymphoma`
    label               : int8       0/1 — decided HERE, once, never re-derived downstream
    molecule_fp         : bytes      ECFP4+MACCS, 2,215 bits packed (features.unpack_fingerprint)
    icd_codes           : list[str]  FLAT ICD-10 list
    earliest_start_date : date       program start; defines the temporal split and maturity cut
    trial_ids, drug_name_raw, indication : ClinicalTrials.gov context for interpretability
    + the admet / target / pathway feature columns

The split files carry no phase or outcome-string columns: the study predicts final approval
only, and `label` is the outcome. Label policy, temporal split, row filtering and the validation
carve all happen HERE. Nothing downstream re-labels, re-splits or re-filters.
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from config import (
    CANDIDATE_DETAIL,
    SEED,
    TEST_PATH,
    TIME_SPLIT_YEAR,
    TRAIN_PATH,
    VALIDATION_FRACTION,
    VALIDATION_PATH,
    LabelConfig,
)

logger = logging.getLogger(__name__)

CANONICAL_CORE = ["candidate_id", "label", "molecule_fp", "icd_codes"]

# Source columns that must NOT pass through to the split files: either redundant with a canonical
# column (`icd10_codes` = icd_codes, `outcome`/`y` = label) or out of the study's scope (phase).
_NOT_PASSED_THROUGH = {"outcome", "y", "icd10_codes", "highest_phase"}


# --------------------------------------------------------------------------- #
# Normalizers
# --------------------------------------------------------------------------- #
def flat_icd(cell) -> list[str]:
    """Coerce any ICD cell (array / flat list-repr) into a clean FLAT list[str]."""
    if cell is None:
        return []
    if isinstance(cell, (list, tuple, np.ndarray)):
        items = list(cell)
    else:
        s = str(cell).strip()
        if not s:
            return []
        try:
            items = [ast.literal_eval(s)]
        except (ValueError, SyntaxError):
            return [s]

    out: list[str] = []

    def rec(x):
        if isinstance(x, str):
            xs = x.strip()
            if xs.startswith("[") and xs.endswith("]"):
                try:
                    rec(ast.literal_eval(xs))
                    return
                except (ValueError, SyntaxError):
                    pass
            if xs:
                out.append(xs)
        elif isinstance(x, (list, tuple, np.ndarray)):
            for e in x:
                rec(e)

    rec(items)
    seen, uniq = set(), []
    for c in out:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


# --------------------------------------------------------------------------- #
# Label
# --------------------------------------------------------------------------- #
def binary_label_with_ongoing(df: pd.DataFrame, label: LabelConfig) -> pd.Series:
    """Float label Series (1.0 / 0.0 / nan) over ``df`` rows; nan = drop."""
    outcome = df["outcome"].astype("string")
    y = pd.Series(np.nan, index=df.index)
    y[outcome.isin(set(label.positive))] = 1.0
    y[outcome.isin(set(label.negative))] = 0.0

    policy = (label.ongoing_policy or "drop").lower()
    if policy == "not_approved":
        y[outcome.eq(label.ongoing_label)] = 0.0
    elif policy != "drop":
        raise ValueError(f"unknown ongoing_policy={policy!r} (expected drop|not_approved)")
    return y


def apply_label(df: pd.DataFrame, label: LabelConfig) -> pd.DataFrame:
    """Filter rows by `outcome` and attach a binary `y` column."""
    if "outcome" not in df.columns:
        raise ValueError("candidate_detail has no `outcome` column")

    n_before = len(df)
    hard_exclude = set(label.exclude_outcomes) - {label.ongoing_label}
    df = df[~df["outcome"].isin(hard_exclude)].copy()

    y = binary_label_with_ongoing(df, label)
    keep = y.notna()
    df = df.loc[keep].copy()
    df["y"] = y.loc[keep].astype(np.int8)

    n_pos = int(df["y"].sum())
    logger.info(
        "label: ongoing_policy=%s; filtered %d -> %d rows; positive=%d (%.1f%%) negative=%d",
        label.ongoing_policy, n_before, len(df), n_pos,
        100.0 * n_pos / max(len(df), 1), len(df) - n_pos,
    )
    return df


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def _year_of(v) -> Optional[int]:
    if v is None:
        return None
    return int(v.year) if hasattr(v, "year") else None


def temporal_split(df: pd.DataFrame, *, column: str, year: int) -> tuple[np.ndarray, np.ndarray]:
    """(train_idx, test_idx): train year <= `year` < test. Rows with no year are dropped."""
    if column not in df.columns:
        raise ValueError(f"{column!r} not in DataFrame")
    years = df[column].apply(_year_of).values
    train_idx = np.flatnonzero([yr is not None and yr <= year for yr in years])
    test_idx = np.flatnonzero([yr is not None and yr > year for yr in years])
    if len(train_idx) == 0 or len(test_idx) == 0:
        raise ValueError(f"temporal split at {year} produced an empty side — check {column}")
    return train_idx, test_idx


def carve_validation(train_df: pd.DataFrame, *, seed: int = SEED,
                     fraction: float = VALIDATION_FRACTION) -> tuple[np.ndarray, np.ndarray]:
    """Stratified (inner_train_idx, validation_idx) positional indices into `train_df`.

    This is the split that used to be carved inside the fitting function. It is materialized to
    disk instead so the validation rows are auditable, and it must stay bit-identical to the
    in-code carve — `tests/test_repro.py::test_split_equivalence` pins that.
    """
    from sklearn.model_selection import train_test_split

    y = train_df["label"].to_numpy(dtype=int)
    return train_test_split(
        np.arange(len(train_df)), test_size=fraction, stratify=y, random_state=seed,
    )


# --------------------------------------------------------------------------- #
# Build
# --------------------------------------------------------------------------- #
def _row_filter(fp: pd.Series, icd: pd.Series) -> tuple[pd.Series, int, int]:
    """Keep rows with a molecule fingerprint (i.e. a structure existed) AND a non-empty ICD list."""
    has_mol = fp.notna()
    has_icd = icd.map(len) > 0
    return has_mol & has_icd, int((~has_mol).sum()), int((has_mol & ~has_icd).sum())


def canonical_frame(label: Optional[LabelConfig] = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The full labeled cohort plus the temporal (train_idx, test_idx) into it."""
    src = pd.read_parquet(CANDIDATE_DETAIL)
    if "candidate_id" not in src.columns:
        raise ValueError(f"{CANDIDATE_DETAIL} has no candidate_id column")
    src = apply_label(src, label or LabelConfig()).reset_index(drop=True)

    if "molecule_fp" not in src.columns:
        raise ValueError(f"{CANDIDATE_DETAIL} has no molecule_fp column")
    icd = src.get("icd10_codes", pd.Series([None] * len(src))).map(flat_icd)

    keep, n_no_mol, n_no_icd = _row_filter(src["molecule_fp"], icd)
    src = src.loc[keep].reset_index(drop=True)
    icd = icd.loc[keep].reset_index(drop=True)
    logger.info("dropped no_molecule=%d no_icd=%d; kept %d rows", n_no_mol, n_no_icd, len(src))

    out = pd.DataFrame({
        "candidate_id": src["candidate_id"].astype(str),
        "label": src["y"].astype(np.int8),
        "molecule_fp": src["molecule_fp"].values,
        "icd_codes": icd,
    })
    passthrough = [c for c in src.columns if c not in out.columns and c not in _NOT_PASSED_THROUGH]
    out = pd.concat([out, src[passthrough].reset_index(drop=True)], axis=1)

    train_idx, test_idx = temporal_split(
        out, column="earliest_start_date", year=TIME_SPLIT_YEAR)
    return out, train_idx, test_idx


def build_splits(*, seed: int = SEED) -> dict[str, Path]:
    """Write train / validation / test parquets. Returns the paths written."""
    frame, train_idx, test_idx = canonical_frame()
    train_all = frame.iloc[train_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)

    inner_idx, val_idx = carve_validation(train_all, seed=seed)
    train = train_all.iloc[inner_idx].reset_index(drop=True)
    validation = train_all.iloc[val_idx].reset_index(drop=True)

    paths = {"train": TRAIN_PATH, "validation": VALIDATION_PATH, "test": TEST_PATH}
    for name, df in (("train", train), ("validation", validation), ("test", test)):
        paths[name].parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(paths[name], index=False)
        logger.info("%-10s %5d rows (%d positive) -> %s",
                    name, len(df), int(df.label.sum()), paths[name])
    return paths


def load_split(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `python scripts/build_dataset.py` first")
    return pd.read_parquet(path)
