"""Paths, the label policy, and the feature-set registry.

Everything configurable lives here: where files are, how the label is defined, which feature
groups make up each released model, and the fixed random seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

# The one immutable input: the labeled drug-indication table. Molecules are carried as
# precomputed ECFP4+MACCS fingerprints (`molecule_fp`, 2,215 packed bits), not structures, and
# drug identifiers are opaque — see README "Data provenance".
CANDIDATE_DETAIL = DATA_DIR / "candidate_detail.parquet"

# The three split files `scripts/build_dataset.py` writes and everything else consumes.
TRAIN_PATH = DATA_DIR / "train.parquet"
VALIDATION_PATH = DATA_DIR / "validation.parquet"
TEST_PATH = DATA_DIR / "test.parquet"

# Fixed in advance and used for every released model: the inner-validation carve, the PCA/SVD
# solver, and XGBoost all draw from it.
SEED = 0

TIME_SPLIT_YEAR = 2019      # train <= this year, test after it

# Probability metrics (Brier, log-loss) are reported on test programs that started on or before
# this year. Later programs are severely right-censored: a 2025-start program can only appear in
# the data if it has already resolved, and almost only approvals resolve that fast, so the observed
# approval rate runs 0.55 / 0.96 / 1.00 for 2024 / 2025 / 2026 against a flat 0.16 across every
# training year. Ranking metrics are reported on the full test set; probability metrics are not
# meaningful where the base rate is a censoring artifact.
MATURITY_CUT_YEAR = 2021
VALIDATION_FRACTION = 0.1   # stratified carve out of the training rows
PCA_COMPONENTS = 50         # per-feature-group bottleneck, identical for every model

# The feature groups a model may be built from.
FEATURE_GROUPS: tuple[str, ...] = (
    "molecule", "disease", "admet", "target", "pathway",
)

# Released model name -> feature groups, in the order they are concatenated.
# ORDER IS SIGNIFICANT: it fixes the column order of the feature matrix.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    # single group
    "molecule":     ("molecule",),
    "disease":      ("disease",),
    "admet":        ("admet",),
    "target":       ("target",),
    "pathway":      ("pathway",),
    # cumulative, built up from molecule+disease
    "molecule_disease":                ("molecule", "disease"),
    "molecule_disease_admet":          ("molecule", "disease", "admet"),
    "molecule_disease_target":         ("molecule", "disease", "target"),
    "molecule_disease_pathway":        ("molecule", "disease", "pathway"),
    "molecule_disease_target_pathway": ("molecule", "disease", "target", "pathway"),
    "full":                            ("molecule", "disease", "target", "pathway", "admet"),
}

# `--features all` is a synonym for the full model's groups, in the full model's order.
ALL_FEATURES: tuple[str, ...] = FEATURE_SETS["full"]

# The two principal models ship a Platt calibrator (probability estimates, Brier); the web tool
# serves the calibrated molecule + disease model. Ranking always uses raw scores.
CALIBRATED_MODELS: frozenset[str] = frozenset({"molecule_disease", "full"})


def parse_features(spec: str) -> tuple[str, ...]:
    """'molecule,disease' or 'all' -> a validated tuple of feature-group names."""
    if spec.strip().lower() == "all":
        return ALL_FEATURES
    feats = tuple(f.strip().lower() for f in spec.split(",") if f.strip())
    if not feats:
        raise ValueError("no feature groups given")
    unknown = [f for f in feats if f not in FEATURE_GROUPS]
    if unknown:
        raise ValueError(f"unknown feature group(s) {unknown}; known: {list(FEATURE_GROUPS)}")
    if len(set(feats)) != len(feats):
        raise ValueError(f"duplicate feature group in {spec!r}")
    return feats


def model_name(features: tuple[str, ...]) -> str:
    """The released name for a feature set, or a derived name for an ad-hoc combination."""
    for name, feats in FEATURE_SETS.items():
        if feats == features:
            return name
    return "_".join(features)


@dataclass
class LabelConfig:
    """Binary label derived from `candidate_detail.outcome` (outcome cutoff 2026-04-15).

    positive = `Approved`: the disease matches an FDA-approved label indication for the drug.
    negative = `Unapproved`: no matching approval, and the program's most recent ClinicalTrials.gov
    update was submitted more than two years before the cutoff. This is an inactivity rule; it does
    not establish efficacy failure. Rows with outcome in `exclude_outcomes` (unresolved programs)
    are dropped.

    `ongoing_policy` governs unresolved `Ongoing` programs:
      "drop"         - exclude them (default; the supervised cohort)
      "not_approved" - count them as not approved by the cutoff (unresolved-inclusion sensitivity)
    """

    positive: tuple[str, ...] = ("Approved",)
    negative: tuple[str, ...] = ("Unapproved",)
    exclude_outcomes: tuple[str, ...] = ("Unknown", "Ongoing")
    ongoing_policy: str = "drop"  # "drop" | "not_approved"
    ongoing_label: str = "Ongoing"
