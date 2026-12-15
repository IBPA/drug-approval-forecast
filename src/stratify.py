"""Seen vs unseen drug stratification of a set of predictions.

A test drug is "seen" if it appeared anywhere in the training data (train + validation). Drug
identity is the `candidate_id` prefix before "__" — the opaque drug key, so `d00042__lymphoma`
-> `d00042`. The seen-minus-unseen gap is the memorization signal the feature analysis reads.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from evaluate import _bootstrap_metric_ci, _max_f1

MIN_STRATUM_N = 20


def drug_key(candidate_id: str) -> str:
    return str(candidate_id).split("__")[0]


def seen_mask(test_df: pd.DataFrame, *training_frames: pd.DataFrame) -> np.ndarray:
    """Boolean mask over `test_df` rows: was this row's drug in any training frame?"""
    train_drugs = set()
    for frame in training_frames:
        train_drugs.update(frame["candidate_id"].astype(str).map(drug_key))
    return test_df["candidate_id"].astype(str).map(lambda e: drug_key(e) in train_drugs).to_numpy(bool)


def stratum_metrics(y, proba, *, groups=None, bootstrap_ci: int = 0) -> dict:
    """ROC-AUC / PR-AUC / max-F1 for one stratum; CIs are drug-clustered when `groups` is given."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y = np.asarray(y).astype(int)
    proba = np.asarray(proba).astype(float)
    base = {"n": int(len(y)), "n_pos": int(y.sum())}
    if len(y) < MIN_STRATUM_N or len(np.unique(y)) < 2:
        return {**base, "roc_auc": float("nan"), "pr_auc": float("nan"),
                "f1": float("nan"), "f1_threshold": float("nan")}

    f1, f1_threshold = _max_f1(y, proba)
    out = {
        **base,
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "f1": f1,
        "f1_threshold": f1_threshold,
    }
    if bootstrap_ci > 0:
        out.update(_bootstrap_metric_ci(y, proba, groups=groups, n_boot=bootstrap_ci,
                                        threshold=f1_threshold))
    return out


def stratify(test_df: pd.DataFrame, y_proba: np.ndarray, seen: np.ndarray,
             *, bootstrap_ci: int = 0) -> dict:
    """ALL / SEEN / UNSEEN metrics for one model's test predictions."""
    y = test_df["label"].to_numpy(dtype=int)
    drug = test_df["candidate_id"].astype(str).map(drug_key).to_numpy()
    return {
        "all": stratum_metrics(y, y_proba, groups=drug, bootstrap_ci=bootstrap_ci),
        "seen": stratum_metrics(y[seen], y_proba[seen], groups=drug[seen], bootstrap_ci=bootstrap_ci),
        "unseen": stratum_metrics(y[~seen], y_proba[~seen], groups=drug[~seen],
                                  bootstrap_ci=bootstrap_ci),
    }
