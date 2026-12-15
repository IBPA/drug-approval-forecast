#!/usr/bin/env python3
"""Disease prioritization: for each drug, rank its candidate diseases and evaluate the ranking.

    python src/disease_prioritization.py

Scores the temporal test set with the released full and molecule + disease models (raw scores, no
retraining) and evaluates within-drug selection, following the manuscript's definitions:

* Pairs: programs are consolidated to (drug, exact ICD-10 code set); a pair's score is the mean over
  its programs. Pairs whose programs disagree on the label are excluded, and only drugs with at
  least one approved and one unapproved pair are evaluated.
* Top-k approval rate: each drug contributes its best min(k, n) pairs; rate = approvals among the
  selected pairs / selected pairs, pooled over drugs.
* Within-drug ROC-AUC (ties count 1/2), average precision and reciprocal rank of the first
  approval, averaged equally over drugs (ROC-AUC, MAP, MRR).
* Tied scores are resolved by the exact expectation over uniformly random tie orders, so row order
  never changes a result.
* 95% CIs: drug-level bootstrap (1,000 resamples, seed 0) over the per-drug values.

`evaluate` also accepts per-repeat scores (`repeat=`), averaging each drug's values over repeats
before averaging over drugs, as for repeated cross-validation.
"""

from __future__ import annotations

import logging
from math import comb

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from config import MODELS_DIR, RESULTS_DIR, SEED, TEST_PATH
from data import load_split

MODELS = {"full": "full", "molecule + disease": "molecule_disease"}
KS = (1, 2, 3, 4, 5, 10)
N_BOOT = 1000


# --------------------------------------------------------------------------- #
# Pairs
# --------------------------------------------------------------------------- #
def icd_key(cell) -> str:
    """The exact ICD-10 code set of a program, as one sortable string."""
    return ";".join(sorted({str(c).strip().upper() for c in cell if str(c).strip()}))


def consolidate_pairs(df: pd.DataFrame, score_cols) -> pd.DataFrame:
    """Programs -> evaluable (drug, ICD set) pairs: mean score, conflicting labels and single-outcome
    drugs dropped."""
    score_cols = list(score_cols)
    d = df.assign(drug=df["candidate_id"].astype(str).str.split("__").str[0],
                  icd_key=df["icd_codes"].map(icd_key))
    p = d.groupby(["drug", "icd_key"], sort=True).agg(
        label=("label", "max"), label_min=("label", "min"), **{c: (c, "mean") for c in score_cols})
    p = p[p["label"] == p["label_min"]].drop(columns="label_min").reset_index()
    g = p.groupby("drug")["label"]
    return p[g.transform("max").eq(1) & g.transform("min").eq(0)].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Per-drug measures (exact expectations over random tie orders)
# --------------------------------------------------------------------------- #
def expected_hits(score: np.ndarray, y: np.ndarray, ks) -> np.ndarray:
    """Expected approvals among the top min(k, n), for each k in `ks`."""
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order].astype(float)
    _, grp = np.unique(-s, return_inverse=True)
    cum = np.cumsum((np.bincount(grp, yy) / np.bincount(grp))[grp])
    return cum[np.minimum(np.asarray(ks), len(y)) - 1]


def _tie_groups(score: np.ndarray, y: np.ndarray):
    """Tied groups, best first: (size, approvals, candidates above, approvals above)."""
    vals, inv = np.unique(-score, return_inverse=True)
    g = np.bincount(inv, minlength=len(vals))
    a = np.bincount(inv, weights=y, minlength=len(vals)).astype(int)
    return zip(g, a, np.r_[0, np.cumsum(g)[:-1]], np.r_[0, np.cumsum(a)[:-1]])


def expected_ap(score: np.ndarray, y: np.ndarray) -> float:
    total = 0.0
    for g, a, o, p in _tie_groups(score, y):
        if a == 0:
            continue
        j = np.arange(1, g + 1)
        others = (j - 1) * (a - 1) / (g - 1) if g > 1 else np.zeros(1)
        total += np.sum(a / g * (p + 1 + others) / (o + j))
    return total / y.sum()


def expected_rr(score: np.ndarray, y: np.ndarray) -> float:
    for g, a, o, _ in _tie_groups(score, y):
        if a > 0:
            return sum(comb(g - j, a - 1) / comb(g, a) / (o + j) for j in range(1, g - a + 2))
    raise ValueError("no approved candidate")


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def per_drug(pairs: pd.DataFrame, score_cols, ks=KS, repeat: str | None = None) -> pd.DataFrame:
    """One row per drug (sorted by drug): pick counts and, per method, hits at each k and the
    within-drug ROC-AUC / AP / RR, averaged over repeats when `repeat` names a column."""
    keys = ["drug"] if repeat is None else [repeat, "drug"]
    rows = []
    for key, g in pairs.groupby(keys, sort=True):
        y = g["label"].to_numpy().astype(int)
        row = {"drug": g["drug"].iat[0], "n_cand": len(y)}
        row.update({f"picks|{k}": min(k, len(y)) for k in ks})
        for m in score_cols:
            s = g[m].to_numpy(dtype=float)
            row.update({f"hits|{k}|{m}": h for k, h in zip(ks, expected_hits(s, y, ks))})
            row.update({f"auc|{m}": roc_auc_score(y, s), f"ap|{m}": expected_ap(s, y),
                        f"rr|{m}": expected_rr(s, y)})
        rows.append(row)
    st = pd.DataFrame(rows)
    assert st.groupby("drug")["n_cand"].nunique().eq(1).all(), "candidate sets differ across repeats"
    return st.groupby("drug", as_index=False, sort=True).mean()


def _stats(st: pd.DataFrame, score_cols, ks) -> dict:
    out = {}
    for m in score_cols:
        for k in ks:
            out[("top_k_rate", k, m)] = st[f"hits|{k}|{m}"].to_numpy().sum() / st[f"picks|{k}"].to_numpy().sum()
        for metric in ("auc", "ap", "rr"):
            out[({"auc": "roc_auc", "ap": "map", "rr": "mrr"}[metric], np.nan, m)] = st[f"{metric}|{m}"].to_numpy().mean()
    return out


def evaluate(pairs: pd.DataFrame, score_cols, *, ks=KS, repeat: str | None = None,
             n_boot: int = N_BOOT, seed: int = SEED) -> pd.DataFrame:
    """Top-k approval rates and ROC-AUC / MAP / MRR with 95% drug-level bootstrap CIs."""
    score_cols = list(score_cols)
    st = per_drug(pairs, score_cols, ks, repeat)
    point = _stats(st, score_cols, ks)
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in point}
    for _ in range(n_boot):
        b = _stats(st.iloc[rng.integers(0, len(st), len(st))], score_cols, ks)
        for key, v in b.items():
            draws[key].append(v)
    rows = []
    for (metric, k, m), v in point.items():
        d = np.asarray(draws[(metric, k, m)], dtype=float)
        lo, hi = np.nanquantile(d, [0.025, 0.975]) if len(d) else (np.nan, np.nan)
        rows.append({"method": m, "metric": metric, "k": k, "estimate": v, "lo": float(lo), "hi": float(hi),
                     "picks": int(st[f"picks|{int(k)}"].sum()) if metric == "top_k_rate" else np.nan})
    out = pd.DataFrame(rows)
    out.attrs.update(drugs=len(st), pairs=int(st["n_cand"].sum()))
    return out


def test_set_pairs() -> pd.DataFrame:
    """Consolidated test-set pairs scored by the released models (raw scores)."""
    from train import load_artifact, score

    test = load_split(TEST_PATH)
    for label, name in MODELS.items():
        test[label] = score(load_artifact(MODELS_DIR / f"{name}.pkl"), test, raw=True)
    return consolidate_pairs(test, MODELS)


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    pairs = test_set_pairs()
    res = evaluate(pairs, MODELS)
    print(f"temporal test set: {res.attrs['drugs']} drugs with mixed outcomes, "
          f"{res.attrs['pairs']} drug-disease pairs ({int(pairs['label'].sum())} approved)\n")
    fmt = res.assign(v=[f"{e:.3f} [{lo:.3f}, {hi:.3f}]" for e, lo, hi in zip(res.estimate, res.lo, res.hi)],
                     row=[f"top-{int(k)} rate ({int(p)} picks)" if mt == "top_k_rate" else mt
                          for mt, k, p in zip(res.metric, res.k, res.picks)])
    print(fmt.pivot(index="row", columns="method", values="v")
          .loc[list(dict.fromkeys(fmt.row)), list(MODELS)].to_string())
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.to_csv(RESULTS_DIR / "disease_prioritization.csv", index=False)
    print(f"\nwrote {RESULTS_DIR / 'disease_prioritization.csv'}")


if __name__ == "__main__":
    main()
