"""Contract tests.

These pin the things that must not drift: the cohort, the validation carve, and — the point of
this repo — that a released artifact reproduces the numbers reported for it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config import (
    CANDIDATE_DETAIL, MODELS_DIR, PCA_COMPONENTS, RESULTS_DIR, SEED,
    TEST_PATH, TRAIN_PATH, VALIDATION_PATH, parse_features,
)
from data import CANONICAL_CORE, carve_validation, load_split

REPO = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not TRAIN_PATH.exists(),
    reason="run `python scripts/build_dataset.py` first",
)


@pytest.fixture(scope="module")
def splits():
    return {n: load_split(p) for n, p in
            (("train", TRAIN_PATH), ("validation", VALIDATION_PATH), ("test", TEST_PATH))}


# --------------------------------------------------------------------------- #
# Cohort
# --------------------------------------------------------------------------- #
def test_canonical_schema(splits):
    for name, df in splits.items():
        for col in CANONICAL_CORE:
            assert col in df.columns, f"{name} missing {col}"
        assert df["label"].isin({0, 1}).all()
        # nothing redundant with the canonical columns, nothing out of scope
        for col in ("example_id", "outcome", "y", "icd10_codes", "highest_phase", "phase"):
            assert col not in df.columns, f"{name} carries {col}"
        # the row filter is what defines the cohort: both inputs must be present
        assert df["molecule_fp"].notna().all()
        assert (df["icd_codes"].map(len) > 0).all()


def test_fingerprint_column_is_well_formed(splits):
    """Every `molecule_fp` unpacks to exactly 2,215 bits, and no released row carries a structure."""
    from features import FP_BITS, unpack_fingerprint

    test = splits["test"]
    assert "smiles" not in test.columns and "smiles_canonical" not in test.columns
    bits = np.stack([unpack_fingerprint(b) for b in test["molecule_fp"].values])
    assert bits.shape == (len(test), FP_BITS)
    assert set(np.unique(bits)) <= {0.0, 1.0}
    assert (bits.sum(axis=1) > 0).mean() > 0.99      # essentially every row has a real structure


def test_cohort_is_frozen(splits):
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    assert (len(train), len(validation), len(test)) == (10347, 1150, 2637)
    assert len(train) + len(validation) + len(test) == 14134
    assert int(train.label.sum()) + int(validation.label.sum()) == 1845
    assert int(test.label.sum()) == 624
    # outcome vocabulary of the source table follows the manuscript's label definition
    outcome = pd.read_parquet(CANDIDATE_DETAIL, columns=["outcome"])["outcome"]
    assert set(outcome) == {"Approved", "Unapproved", "Ongoing"}
    assert int((outcome != "Ongoing").sum()) == 31977 and int((outcome == "Ongoing").sum()) == 23373
    # temporal split: training ends in 2019, test starts in 2020
    for df in (train, validation):
        assert df.earliest_start_date.map(lambda d: d.year).max() == 2019
    assert test.earliest_start_date.map(lambda d: d.year).min() == 2020


def test_no_example_leaks_between_splits(splits):
    ids = {n: set(df.candidate_id) for n, df in splits.items()}
    assert not ids["train"] & ids["validation"]
    assert not ids["train"] & ids["test"]
    assert not ids["validation"] & ids["test"]


def test_split_equivalence(splits):
    """train + validation must equal the stratified carve the fitting code used to do inline,
    so materializing the split to disk changed nothing about what the models see."""
    train_all = pd.concat([splits["train"], splits["validation"]], ignore_index=True)
    # rebuild the parent frame in its original order, then re-derive the carve
    from data import canonical_frame

    frame, train_idx, _ = canonical_frame()
    parent = frame.iloc[train_idx].reset_index(drop=True)
    inner_idx, val_idx = carve_validation(parent, seed=SEED)
    assert set(parent.iloc[inner_idx].candidate_id) == set(splits["train"].candidate_id)
    assert set(parent.iloc[val_idx].candidate_id) == set(splits["validation"].candidate_id)
    assert len(train_all) == len(parent)


# --------------------------------------------------------------------------- #
# The artifact guarantee
# --------------------------------------------------------------------------- #
ARTIFACTS = ["full", "molecule_disease"]


@pytest.mark.parametrize("name", ARTIFACTS)
def test_artifact_reproduces_reported_predictions(name, splits):
    """A released model, loaded from disk, must reproduce the predictions reported for it — exactly.

    This is the whole point of the repo: `evaluate.py --model models/<name>.pkl` has to agree with
    what training recorded. It holds because train.py generates the reported predictions *from the
    reloaded artifact*, never from the in-memory objects.
    """
    artifact_path = MODELS_DIR / f"{name}.pkl"
    preds_path = RESULTS_DIR / f"{name}_predictions.parquet"
    if not (artifact_path.exists() and preds_path.exists()):
        pytest.skip(f"{name} not trained yet")

    from train import load_artifact, score

    reported = pd.read_parquet(preds_path)
    artifact = load_artifact(artifact_path)
    # `y_proba` is the raw score for every released model — one basis across files
    y = score(artifact, splits["test"], raw=True)
    assert np.array_equal(y, reported.y_proba.to_numpy()), (
        f"{name}: artifact drifted from its reported predictions "
        f"(max |dy| = {np.abs(y - reported.y_proba.to_numpy()).max():.3e})")
    # calibrated models also ship their calibrated probabilities, and those must round-trip too
    if artifact.get("calibrator") is not None:
        assert "y_proba_calibrated" in reported.columns
        yc = score(artifact, splits["test"])
        assert np.array_equal(yc, reported.y_proba_calibrated.to_numpy())


# 2020-21 cohort Brier of the calibrated model (Supplementary Table 5A)
CALIBRATED_BRIER_2020_21 = {"full": 0.1013, "molecule_disease": 0.0992}


@pytest.mark.parametrize("name", sorted(CALIBRATED_BRIER_2020_21))
def test_calibration_improves_probabilities(name, splits):
    """Platt calibration must leave ranking untouched and improve the probability scale.

    "Improve" is measured on the mature cohort (programs starting <= MATURITY_CUT_YEAR). Later
    test programs are severely right-censored — only fast-resolving programs appear, and those are
    overwhelmingly approvals, so the observed rate reaches 0.55/0.96/1.00 for 2024/2025/2026
    against a flat 0.16 in every training year. Brier over the full test set is therefore scored
    against a base rate that is an artifact, and calibration looks harmful there while being
    clearly beneficial (0.1152 -> 0.1013 full; 0.1232 -> 0.0992 molecule + disease) on the cohort
    where the labels are mature.
    """
    artifact_path = MODELS_DIR / f"{name}.pkl"
    if not artifact_path.exists():
        pytest.skip(f"{name} not trained yet")

    from train import load_artifact, score
    from evaluate import metrics

    artifact = load_artifact(artifact_path)
    assert artifact.get("calibrator") is not None, f"{name} ships no calibrator"

    y = splits["test"].label.to_numpy(dtype=int)
    cal = metrics(y, score(artifact, splits["test"]))
    raw = metrics(y, score(artifact, splits["test"], raw=True))
    # a strictly increasing map cannot reorder predictions, so rank metrics are invariant
    assert cal["roc_auc"] == pytest.approx(raw["roc_auc"], abs=1e-12)
    assert cal["pr_auc"] == pytest.approx(raw["pr_auc"], abs=1e-12)
    assert cal["f1"] == pytest.approx(raw["f1"], abs=1e-12)
    # on the mature cohort, calibration must measurably improve both probability metrics
    from train import calibration_report

    rep = calibration_report(artifact, splits["test"], score(artifact, splits["test"]))
    mature = rep["mature"]
    assert mature["brier_calibrated"] < mature["brier_raw"], mature
    assert mature["log_loss_calibrated"] < mature["log_loss_raw"], mature
    assert mature["n"] == 1486
    assert mature["brier_calibrated"] == pytest.approx(CALIBRATED_BRIER_2020_21[name], abs=5e-5)


# Supplementary Table 3: ROC-AUC and AP with 95% drug-cluster bootstrap CIs (B = 1,000, seed 0).
SI_TABLE_3 = {
    "full": {"roc_auc": (0.7714, 0.7442, 0.7972), "pr_auc": (0.5588, 0.5066, 0.6102)},
    "molecule_disease": {"roc_auc": (0.7734, 0.7475, 0.7985), "pr_auc": (0.5500, 0.4954, 0.6075)},
}


@pytest.mark.parametrize("name", sorted(SI_TABLE_3))
def test_cluster_bootstrap_matches_manuscript(name, splits):
    """The evaluator's drug-cluster bootstrap reproduces the manuscript's confidence intervals."""
    artifact_path = MODELS_DIR / f"{name}.pkl"
    if not artifact_path.exists():
        pytest.skip(f"{name} not trained yet")

    from evaluate import evaluate_predictions
    from train import load_artifact, score

    test = splits["test"]
    preds = pd.DataFrame({"candidate_id": test["candidate_id"], "label": test["label"],
                          "y_proba": score(load_artifact(artifact_path), test, raw=True)})
    m = evaluate_predictions(preds, bootstrap_ci=1000, seed=0)["overall"]
    for metric, (est, lo, hi) in SI_TABLE_3[name].items():
        got = (m[metric], m[f"{metric}_lo"], m[f"{metric}_hi"])
        assert got == pytest.approx((est, lo, hi), abs=5e-5), (metric, got)


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
_SNIPPET = """
import sys
sys.path.insert(0, {src!r})
from config import PCA_COMPONENTS, SEED, TRAIN_PATH, VALIDATION_PATH, TEST_PATH
from data import load_split
from train import fit_model
tr, va, te = load_split(TRAIN_PATH), load_split(VALIDATION_PATH), load_split(TEST_PATH)
pipe, clf = fit_model(tr, va, ("molecule", "disease"), seed=SEED, n_components=PCA_COMPONENTS)
print(repr(float(clf.predict_proba(pipe.transform(te))[:, 1].sum())))
"""


def test_training_is_deterministic_across_processes():
    """Two fresh interpreters must agree exactly.

    They only do because the encoder vocabularies are ranked with an explicit tie-break
    (`encoders.rank_vocab`). Ranking by `Counter.most_common` alone makes the fitted column order
    depend on PYTHONHASHSEED, which moves ROC-AUC by ~0.01 between runs.
    """
    snippet = _SNIPPET.format(src=str(REPO / "src"))
    outs = [subprocess.run([sys.executable, "-c", snippet], cwd=REPO,
                           capture_output=True, text=True, check=True).stdout.strip()
            for _ in range(2)]
    assert outs[0] == outs[1], f"nondeterministic across processes: {outs}"


def _brute_force_ranking(score, y, k):
    """Top-k hits, AP and RR averaged over every tie-breaking order (all n! secondary keys)."""
    import itertools

    hits = ap = rr = 0.0
    perms = list(itertools.permutations(range(len(y))))
    for perm in perms:
        yy = y[np.lexsort((np.array(perm), -score))]
        ranks = np.flatnonzero(yy) + 1
        hits += yy[:k].sum()
        ap += np.mean(np.arange(1, len(ranks) + 1) / ranks)
        rr += 1 / ranks[0]
    return hits / len(perms), ap / len(perms), rr / len(perms)


def test_disease_ranking_tie_handling():
    """Closed-form top-k / AP / RR equal the average over all tie orders; constant scores = random."""
    from disease_prioritization import expected_ap, expected_hits, expected_rr

    rng = np.random.default_rng(0)
    for _ in range(100):
        n = int(rng.integers(2, 7))
        y = rng.permutation(np.r_[0, 1, rng.integers(0, 2, n - 2)])
        for s in (rng.integers(0, 3, n).astype(float), np.zeros(n), rng.normal(size=n)):
            for k in (1, 2, 3):
                hits, ap, rr = _brute_force_ranking(s, y, k)
                assert np.isclose(expected_hits(s, y, [k])[0], hits)
            assert np.isclose(expected_ap(s, y), ap) and np.isclose(expected_rr(s, y), rr)
        assert np.allclose(expected_hits(np.zeros(n), y, [1, 2, 3]), np.minimum([1, 2, 3], n) * y.mean())


def test_disease_prioritization_on_test_set():
    """Within-drug disease ranking of the released models on the temporal test set (pinned)."""
    if not all((MODELS_DIR / f"{m}.pkl").exists() for m in ("full", "molecule_disease")):
        pytest.skip("models not trained yet")
    from disease_prioritization import MODELS, evaluate, test_set_pairs

    res = evaluate(test_set_pairs(), MODELS, n_boot=0)
    assert res.attrs == {"drugs": 212, "pairs": 1105}
    est = res.set_index(["method", "metric", res.k.fillna(0).astype(int)])["estimate"]
    assert est[("full", "top_k_rate", 1)] == pytest.approx(0.613208, abs=1e-6)
    assert est[("molecule + disease", "top_k_rate", 1)] == pytest.approx(0.599057, abs=1e-6)
    assert est[("full", "roc_auc", 0)] == pytest.approx(0.664493, abs=1e-6)
    assert est[("molecule + disease", "roc_auc", 0)] == pytest.approx(0.660993, abs=1e-6)
