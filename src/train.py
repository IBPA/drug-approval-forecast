"""Train one feature configuration and release it as a model artifact.

    python src/train.py --features molecule,disease
    python src/train.py --features all
    python src/train.py --features molecule,disease --calibrate

One code path covers every ablation cell: `--features` selects which groups enter, and the
hyperparameters are held constant across configurations.

**The artifact is the source of truth.** After fitting, this script saves `models/<name>.pkl`,
**reloads it from disk**, and produces the published predictions and metrics *from the reloaded
object*. That makes `evaluate.py --model models/<name>.pkl` agree with training by construction
rather than by luck: a fitted sklearn reducer and its unpickled copy can differ by ~1e-6 through
BLAS kernel selection, which XGBoost amplifies at its split thresholds, so anything that reports
train-time numbers for an artifact users load is reporting numbers they cannot reproduce.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import fit_calibrator
from config import (
    CALIBRATED_MODELS,
    MATURITY_CUT_YEAR,
    MODELS_DIR,
    PCA_COMPONENTS,
    RESULTS_DIR,
    SEED,
    TEST_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
    model_name,
    parse_features,
)
from data import load_split
from evaluate import evaluate_predictions, metrics
from features import FeaturePipeline
from model import build_model

logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _provenance() -> dict:
    import numpy, sklearn, xgboost

    return {"numpy": numpy.__version__, "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__}


def fit_model(train_df: pd.DataFrame, validation_df: pd.DataFrame, features, *,
              seed: int = SEED, n_components: int | None = PCA_COMPONENTS):
    """Fit the pipeline on train only, then the classifier with validation for early stopping."""
    pipeline = FeaturePipeline.fit(train_df, features, seed=seed, n_components=n_components)
    X_train, X_val = pipeline.transform(train_df), pipeline.transform(validation_df)
    y_train = train_df["label"].to_numpy(dtype=int)
    y_val = validation_df["label"].to_numpy(dtype=int)

    n_pos = int(y_train.sum())
    spw = (len(y_train) - n_pos) / n_pos if n_pos else 1.0
    clf = build_model("xgb", scale_pos_weight=spw, random_state=seed)
    clf.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    logger.info("features %s -> X_train=%s (pca=%s)", list(features), X_train.shape, n_components)
    return pipeline, clf


def save_artifact(path: Path, *, pipeline, clf, calibrator, features, seed: int,
                  train_df: pd.DataFrame) -> Path:
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "pipeline": pipeline,
        "clf": clf,
        "calibrator": calibrator,
        "features": list(features),
        "seed": seed,
        "base_rate": float(train_df["label"].mean()),
        "n_train": int(len(train_df)),
        "provenance": _provenance(),
        "test_sha256": _sha256(TEST_PATH) if TEST_PATH.exists() else None,
    }, path)
    return path


def load_artifact(path: Path) -> dict:
    import joblib

    if not Path(path).exists():
        raise FileNotFoundError(f"no model at {path} — train it with `python src/train.py`")
    return joblib.load(path)


def score(artifact: dict, df: pd.DataFrame, *, raw: bool = False) -> np.ndarray:
    """Probabilities for `df` from a loaded artifact, calibrated when one is stored."""
    p = artifact["clf"].predict_proba(artifact["pipeline"].transform(df))[:, 1]
    cal = artifact.get("calibrator")
    if cal is not None and not raw:
        p = np.asarray(cal.predict(p), dtype=float)
    return p


def train(features, *, seed: int = SEED, calibrate: bool | None = None,
          out_path: Path | None = None, bootstrap_ci: int = 1000) -> dict:
    name = model_name(tuple(features))
    out_path = Path(out_path) if out_path else MODELS_DIR / f"{name}.pkl"
    if calibrate is None:
        calibrate = name in CALIBRATED_MODELS

    train_df = load_split(TRAIN_PATH)
    validation_df = load_split(VALIDATION_PATH)
    test_df = load_split(TEST_PATH)

    logger.info("=== %s: features=%s seed=%d calibrate=%s ===", name, list(features), seed, calibrate)
    pipeline, clf = fit_model(train_df, validation_df, features, seed=seed)

    calibrator = None
    if calibrate:
        calibrator = fit_calibrator(train_df, validation_df, features,
                                    seed=seed, n_components=PCA_COMPONENTS)

    save_artifact(out_path, pipeline=pipeline, clf=clf, calibrator=calibrator,
                  features=features, seed=seed, train_df=train_df)

    # Everything reported from here on comes from the artifact as a user will load it.
    # `y_proba` is the RAW model score for every model, so all released prediction files share one
    # basis and threshold-dependent metrics are comparable across models. The served model's
    # calibrated probabilities travel alongside in `y_proba_calibrated`.
    artifact = load_artifact(out_path)
    y_proba = score(artifact, test_df, raw=True)
    preds = pd.DataFrame({
        "candidate_id": test_df["candidate_id"].astype(str).values,
        "label": test_df["label"].to_numpy(dtype=np.int8),
        "start_year": test_df["earliest_start_date"].map(lambda d: d.year).to_numpy(),
        "y_proba": y_proba.astype(float),
    })
    if calibrator is not None:
        preds["y_proba_calibrated"] = score(artifact, test_df).astype(float)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    preds_path = RESULTS_DIR / f"{name}_predictions.parquet"
    preds.to_parquet(preds_path, index=False)

    payload = {
        "model": name,
        "features": list(features),
        "seed": seed,
        "calibrated": calibrator is not None,
        "artifact": out_path.name,
        **evaluate_predictions(preds, bootstrap_ci=bootstrap_ci),
    }
    if calibrator is not None:
        payload["calibration"] = calibration_report(
            artifact, test_df, preds["y_proba_calibrated"].to_numpy())
    (RESULTS_DIR / f"{name}_metrics.json").write_text(json.dumps(payload, indent=2, default=str))

    o = payload["overall"]
    logger.info("%s: ROC-AUC=%.4f PR-AUC=%.4f F1=%.4f (n=%d) -> %s",
                name, o["roc_auc"], o["pr_auc"], o["f1"], payload["n"], out_path)
    return payload


def calibration_report(artifact: dict, test_df: pd.DataFrame, calibrated: np.ndarray) -> dict:
    """Raw vs calibrated probability metrics, on the full test set and on the mature cohort.

    Brier and log-loss on the full test set are dominated by heavily right-censored recent
    programs (see config.MATURITY_CUT_YEAR), where the observed approval rate is an artifact
    rather than a rate. The mature cohort is the basis on which these numbers mean something.
    """
    raw = score(artifact, test_df, raw=True)
    y = test_df["label"].to_numpy(dtype=int)
    year = test_df["earliest_start_date"].map(lambda d: d.year).to_numpy()
    out = {"maturity_cut_year": MATURITY_CUT_YEAR}
    for label, mask in (("full_test", np.ones(len(test_df), dtype=bool)),
                        ("mature", year <= MATURITY_CUT_YEAR)):
        r, c = metrics(y[mask], raw[mask]), metrics(y[mask], calibrated[mask])
        out[label] = {
            "n": int(mask.sum()),
            "base_rate": float(y[mask].mean()),
            "brier_raw": r["brier"], "brier_calibrated": c["brier"],
            "log_loss_raw": r["log_loss"], "log_loss_calibrated": c["log_loss"],
        }
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", required=True,
                   help="comma-separated groups (molecule,disease,admet,target,pathway,"
                        "target_genes) or 'all'")
    p.add_argument("--seed", type=int, default=SEED, help=f"random seed (default {SEED})")
    p.add_argument("--out", type=Path, default=None, help="artifact path (default models/<name>.pkl)")
    p.add_argument("--calibrate", action="store_true", default=None,
                   help="fit a Platt calibrator (default: only for the served model)")
    p.add_argument("--no-calibrate", dest="calibrate", action="store_false",
                   help="skip calibration even for the served model")
    p.add_argument("--bootstrap-ci", type=int, default=1000,
                   help="bootstrap resamples for 95%% CIs (0 = off)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    payload = train(parse_features(args.features), seed=args.seed, calibrate=args.calibrate,
                    out_path=args.out, bootstrap_ci=args.bootstrap_ci)
    o = payload["overall"]
    print(f"{payload['model']:34s} ROC-AUC={o['roc_auc']:.4f} PR-AUC={o['pr_auc']:.4f} "
          f"F1={o['f1']:.4f} (n={payload['n']})")


if __name__ == "__main__":
    main()
