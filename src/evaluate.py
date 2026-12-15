"""Metrics for binary classification over a predictions parquet."""

from __future__ import annotations

import numpy as np


# Metrics that get bootstrap confidence intervals.
_CI_METRICS: tuple[str, ...] = ("roc_auc", "pr_auc", "f1")


def _bootstrap_metric_ci(
    y_true,
    y_proba,
    *,
    groups=None,
    n_boot: int = 1000,
    level: float = 0.95,
    seed: int = 0,
    threshold: float = 0.5,
) -> dict:
    """Bootstrap-percentile CIs for ROC-AUC, PR-AUC and F1.

    With `groups` (the drug key of each row) this is the manuscript's drug-cluster bootstrap: drugs
    are coded in row order, each resample draws drugs with replacement (`default_rng(seed)`,
    `bincount(integers(0, n_drugs, n_drugs))`), and every row carries its drug's draw count as a
    weight, so all programs of a drug enter or leave together. Without `groups`, rows are resampled.
    Single-class resamples (AUC undefined) are skipped; if none survive, NaN.
    """
    import pandas as pd
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)
    y_pred = (y_proba >= threshold).astype(int)
    n = len(y_true)
    codes = pd.factorize(np.asarray(groups))[0] if groups is not None else np.arange(n)
    n_units = int(codes.max()) + 1 if n else 0
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {m: [] for m in _CI_METRICS}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, n_units, n_units), minlength=n_units)[codes].astype(float)
        if (w * y_true).sum() == 0 or (w * (1 - y_true)).sum() == 0:
            continue
        samples["roc_auc"].append(float(roc_auc_score(y_true, y_proba, sample_weight=w)))
        samples["pr_auc"].append(float(average_precision_score(y_true, y_proba, sample_weight=w)))
        samples["f1"].append(float(f1_score(y_true, y_pred, sample_weight=w)))

    alpha = (1.0 - level) / 2.0
    out: dict = {}
    for m in _CI_METRICS:
        vals = samples[m]
        if vals:
            out[f"{m}_lo"] = float(np.quantile(vals, alpha))
            out[f"{m}_hi"] = float(np.quantile(vals, 1.0 - alpha))
        else:
            out[f"{m}_lo"] = float("nan")
            out[f"{m}_hi"] = float("nan")
    return out


def _max_f1(y_true, y_proba) -> tuple[float, float]:
    """Best achievable F1 over all thresholds, and the threshold that attains it. Single source of
    truth for the F1 reported by both `metrics` (results) and `stratify` (ablation)."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1s = np.nan_to_num(2 * prec * rec / (prec + rec))
    best = int(np.argmax(f1s))
    threshold = float(thr[best]) if best < len(thr) else 1.0
    return float(f1s[best]), threshold


def metrics(
    y_true,
    y_proba,
    *,
    threshold: float = 0.5,
    bootstrap_ci: int = 0,
    ci_seed: int = 0,
    groups=None,
) -> dict:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        confusion_matrix,
        log_loss,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba).astype(float)
    y_pred = (y_proba >= threshold).astype(int)  # operating point for confusion / balanced-accuracy

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    multiclass = len(set(y_true.tolist())) > 1

    # F1 is reported as max-F1 (best threshold), matching `stratify`/`dsm ablation`.
    f1, f1_threshold = _max_f1(y_true, y_proba) if multiclass else (float("nan"), float("nan"))

    out = {
        "n": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "n_neg": int((1 - y_true).sum()),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if multiclass else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_proba)) if multiclass else float("nan"),
        "f1": f1,
        "f1_threshold": f1_threshold,
        "brier": float(brier_score_loss(y_true, y_proba)),
        "log_loss": float(log_loss(y_true, np.clip(y_proba, 1e-7, 1 - 1e-7))) if multiclass else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "threshold": float(threshold),  # operating point for confusion matrix / balanced-accuracy
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }
    if bootstrap_ci > 0:
        # F1 CI at its max-F1 threshold (matches stratify); ROC/PR CIs are threshold-free.
        ci_threshold = f1_threshold if f1_threshold == f1_threshold else threshold
        out.update(
            _bootstrap_metric_ci(
                y_true, y_proba, groups=groups, n_boot=bootstrap_ci, seed=ci_seed,
                threshold=ci_threshold,
            )
        )
    return out


def evaluate_predictions(
    predictions,
    *,
    bootstrap_ci: int = 0,
    seed: int = 0,
) -> dict:
    """Score a canonical predictions parquet (or DataFrame) -> metrics dict.

    Reads `label` and `y_proba`, and `candidate_id` when present: its drug key (the part before
    "__") clusters the bootstrap by drug. This is the single evaluator every model flows through.
    """
    import pandas as pd

    df = predictions if isinstance(predictions, pd.DataFrame) else pd.read_parquet(predictions)
    groups = (df["candidate_id"].astype(str).str.split("__").str[0].to_numpy()
              if "candidate_id" in df.columns else None)
    return {
        "n": int(len(df)),
        "n_pos": int(df["label"].sum()),
        "overall": metrics(df["label"].to_numpy(), df["y_proba"].to_numpy(),
                           bootstrap_ci=bootstrap_ci, ci_seed=seed, groups=groups),
    }


# --------------------------------------------------------------------------- #
# CLI — verify a released model against a held-out file
# --------------------------------------------------------------------------- #
def _print_block(title: str, m: dict) -> None:
    def ci(key):
        lo, hi = m.get(f"{key}_lo"), m.get(f"{key}_hi")
        if isinstance(lo, float) and lo == lo and isinstance(hi, float) and hi == hi:
            return f"{m[key]:.4f} [{lo:.4f}, {hi:.4f}]"
        return f"{m[key]:.4f}"

    print(f"\n{title}  (n={m['n']}, positives={m['n_pos']})")
    print(f"  ROC-AUC  {ci('roc_auc')}")
    print(f"  PR-AUC   {ci('pr_auc')}")
    print(f"  F1       {ci('f1')}   at threshold {m['f1_threshold']:.4f}")
    for k in ("brier", "log_loss"):
        if k in m:
            print(f"  {k:8s} {m[k]:.4f}")


def main(argv=None) -> None:
    import argparse
    from pathlib import Path

    import pandas as pd

    p = argparse.ArgumentParser(
        description="Score a released model artifact on a held-out split.")
    p.add_argument("--model", required=True, type=Path, help="path to models/<name>.pkl")
    p.add_argument("--test", default=None, type=Path, help="test parquet (default data/test.parquet)")
    p.add_argument("--stratify", action="store_true",
                   help="also break results down by seen vs unseen drugs")
    p.add_argument("--calibrated", action="store_true",
                   help="score with the artifact's Platt calibrator, when it ships one. "
                        "Default is the raw score, the basis every reported metric uses; ranking "
                        "metrics are identical either way.")
    p.add_argument("--bootstrap-ci", type=int, default=1000,
                   help="drug-cluster bootstrap resamples for 95%% CIs (0 = off)")
    args = p.parse_args(argv)

    from config import TEST_PATH, TRAIN_PATH, VALIDATION_PATH
    from data import load_split
    from train import load_artifact, score

    artifact = load_artifact(args.model)
    test_df = load_split(args.test or TEST_PATH)

    stored = artifact.get("provenance") or {}
    import numpy, sklearn, xgboost
    current = {"numpy": numpy.__version__, "scikit_learn": sklearn.__version__,
               "xgboost": xgboost.__version__}
    drift = {k: (v, current[k]) for k, v in stored.items() if current.get(k) != v}
    if drift:
        print("warning: library versions differ from those the model was trained with:")
        for k, (was, now) in drift.items():
            print(f"  {k}: trained with {was}, running {now}")

    calibrated = artifact.get("calibrator") is not None and args.calibrated
    y_proba = score(artifact, test_df, raw=not args.calibrated)

    print(f"model      {args.model.name}")
    print(f"features   {','.join(artifact.get('features', []))}")
    print(f"seed       {artifact.get('seed')}")
    print(f"scores     {'Platt-calibrated' if calibrated else 'raw (uncalibrated)'}")

    preds = pd.DataFrame({"candidate_id": test_df["candidate_id"].to_numpy(),
                          "label": test_df["label"].to_numpy(), "y_proba": y_proba})
    result = evaluate_predictions(preds, bootstrap_ci=args.bootstrap_ci)
    _print_block("overall", result["overall"])

    if artifact.get("calibrator") is not None:
        from config import MATURITY_CUT_YEAR
        from train import calibration_report

        rep = calibration_report(artifact, test_df, score(artifact, test_df))
        m = rep["mature"]
        print(f"\ncalibration effect (test programs starting <= {MATURITY_CUT_YEAR}, "
              f"n={m['n']}, base rate {m['base_rate']:.3f})")
        print(f"  Brier      {m['brier_raw']:.4f} raw -> {m['brier_calibrated']:.4f} calibrated")
        print(f"  log-loss   {m['log_loss_raw']:.4f} raw -> {m['log_loss_calibrated']:.4f} calibrated")
        f = rep["full_test"]
        print(f"  (full test set, n={f['n']}: Brier {f['brier_raw']:.4f} -> "
              f"{f['brier_calibrated']:.4f}; later programs are right-censored, so its"
              f" base rate of {f['base_rate']:.3f} is an artifact)")

    if args.stratify:
        from stratify import seen_mask, stratify as stratify_fn

        seen = seen_mask(test_df, load_split(TRAIN_PATH), load_split(VALIDATION_PATH))
        strata = stratify_fn(test_df, y_proba, seen, bootstrap_ci=args.bootstrap_ci)
        for name in ("seen", "unseen"):
            _print_block(f"{name} drugs", strata[name])
        s, u = strata["seen"]["roc_auc"], strata["unseen"]["roc_auc"]
        print(f"\nseen - unseen ROC-AUC gap: {s - u:+.4f}")


if __name__ == "__main__":
    main()
