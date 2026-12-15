"""Platt (logistic) probability calibration.

The full and molecule + disease models ship a calibrator (`config.CALIBRATED_MODELS`). Calibration is
a monotone transform, so it leaves ROC-AUC and PR-AUC unchanged and moves only Brier, log-loss and
threshold-dependent metrics — `train.py` records both raw and calibrated Brier/log-loss so the
effect is visible.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class PlattCalibrator:
    """Maps a raw model score to a probability via a fitted sigmoid.

    Smooth and monotone — unlike isotonic it neither collapses score ranges into flat steps nor
    overfits a sparse high tail to certainty. Picklable; exposes `.predict()`.
    """

    def __init__(self, lr):
        self._lr = lr

    def predict(self, x):
        x = np.asarray(x, dtype=float).reshape(-1, 1)
        return self._lr.predict_proba(x)[:, 1]

    @classmethod
    def fit(cls, scores, labels) -> "PlattCalibrator":
        from sklearn.linear_model import LogisticRegression

        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(np.asarray(scores, dtype=float).reshape(-1, 1), np.asarray(labels, dtype=int))
        return cls(lr)


def fit_calibrator(train_df, validation_df, features, *, seed: int, n_components: int | None,
                   folds: int = 5) -> PlattCalibrator:
    """Fit on cross-validated out-of-fold predictions over train + validation.

    Each fold is scored by a model trained on the others, so no row calibrates itself. Far more
    (and cleaner) calibration data than reusing the validation slice the classifier early-stopped
    on. Costs `folds` extra fits, which is why only the models in `config.CALIBRATED_MODELS` get one.
    """
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold

    from features import FeaturePipeline
    from model import build_model

    pool = pd.concat([train_df, validation_df], ignore_index=True)
    y = pool["label"].to_numpy(dtype=int)
    oof = np.zeros(len(pool), dtype=float)

    from data import carve_validation

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for k, (fit_idx, oof_idx) in enumerate(skf.split(np.arange(len(pool)), y), 1):
        logger.info("calibration fold %d/%d", k, folds)
        fold_df = pool.iloc[fit_idx].reset_index(drop=True)
        held = pool.iloc[oof_idx].reset_index(drop=True)
        # each fold gets its own early-stopping slice, mirroring how the released models train
        inner_idx, val_idx = carve_validation(fold_df, seed=seed)
        fit_df = fold_df.iloc[inner_idx].reset_index(drop=True)
        val_df = fold_df.iloc[val_idx].reset_index(drop=True)

        pipe = FeaturePipeline.fit(fit_df, features, seed=seed, n_components=n_components)
        y_fit = fit_df["label"].to_numpy(dtype=int)
        n_pos = int(y_fit.sum())
        clf = build_model("xgb", scale_pos_weight=(len(y_fit) - n_pos) / n_pos if n_pos else 1.0,
                          random_state=seed)
        clf.fit(pipe.transform(fit_df), y_fit,
                X_val=pipe.transform(val_df), y_val=val_df["label"].to_numpy(dtype=int))
        oof[oof_idx] = clf.predict_proba(pipe.transform(held))[:, 1]

    return PlattCalibrator.fit(oof, y)
