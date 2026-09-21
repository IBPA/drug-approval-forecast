#!/usr/bin/env python3
"""Train every released model and rebuild the feature-ablation table.

    python scripts/reproduce_main_results.py            # all 12 configurations
    python scripts/reproduce_main_results.py --skip-existing

Each cell is the same pipeline with a different `--features` value, so this is a loop over
`config.FEATURE_SETS`, not twelve implementations. Writes models/*.pkl, per-model predictions and
metrics under results/, and the summary table results/ablation_summary.csv.

Every variant is scored on all / seen / unseen drugs against the full model, because a group that
only helps on drugs already seen in training is memorization, not generalization.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from config import (  # noqa: E402
    FEATURE_SETS, MODELS_DIR, RESULTS_DIR, SEED, TEST_PATH, TRAIN_PATH, VALIDATION_PATH,
)
from data import load_split  # noqa: E402
from stratify import seen_mask, stratify  # noqa: E402
from train import load_artifact, score, train  # noqa: E402

FULL = "full"
STRATA = ("all", "seen", "unseen")
METRICS = ("roc_auc", "pr_auc", "f1")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-existing", action="store_true",
                   help="reuse an artifact if models/<name>.pkl already exists")
    p.add_argument("--bootstrap-ci", type=int, default=0,
                   help="bootstrap resamples for the summary table (0 = off, the default)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    test_df = load_split(TEST_PATH)
    seen = seen_mask(test_df, load_split(TRAIN_PATH), load_split(VALIDATION_PATH))

    records: dict[str, dict] = {}
    for name, features in FEATURE_SETS.items():
        artifact_path = MODELS_DIR / f"{name}.pkl"
        if not (args.skip_existing and artifact_path.exists()):
            train(features, seed=SEED, bootstrap_ci=0)
        y_proba = score(load_artifact(artifact_path), test_df, raw=True)  # one basis for all rows
        records[name] = stratify(test_df, y_proba, seen, bootstrap_ci=args.bootstrap_ci)

    rows = []
    full = records[FULL]
    ordered = [FULL] + sorted((n for n in records if n != FULL),
                              key=lambda n: -(records[n]["unseen"].get("roc_auc") or -1))
    for name in ordered:
        for stratum in STRATA:
            m, fm = records[name][stratum], full[stratum]
            row = {"model": name, "stratum": stratum, "n": m["n"], "n_pos": m["n_pos"]}
            for k in METRICS:
                row[k] = m.get(k)
                row[f"d_{k}"] = None if m.get(k) is None or fm.get(k) is None else m[k] - fm[k]
            rows.append(row)

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / "ablation_summary.csv"
    df.to_csv(out, index=False)

    def fmt(v, signed=False):
        if v is None or (isinstance(v, float) and v != v):
            return "   nan"
        return f"{v:+.4f}" if signed else f"{v:.4f}"

    cols = ["model", "stratum", "n", "roc_auc", "d_roc_auc", "pr_auc", "d_pr_auc", "f1", "d_f1"]
    table = [{**{c: str(r[c]) for c in ("model", "stratum")}, "n": str(int(r["n"])),
              **{c: fmt(r[c], c.startswith("d_")) for c in cols if c not in ("model", "stratum", "n")}}
             for _, r in df.iterrows()]
    w = {c: max(len(c), *(len(t[c]) for t in table)) for c in cols}
    print()
    print("  ".join(c.ljust(w[c]) for c in cols))
    print("  ".join("-" * w[c] for c in cols))
    prev = None
    for t in table:
        if prev is not None and t["model"] != prev:
            print()
        print("  ".join(t[c].ljust(w[c]) for c in cols))
        prev = t["model"]
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
