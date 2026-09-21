#!/usr/bin/env python3
"""Build data/{train,validation,test}.parquet from data/candidate_detail.parquet.

    python scripts/build_dataset.py

Every modeling decision — label policy, row filter, temporal split, and the stratified validation
carve — is made once, in src/data.py. Re-run only if the source table changes.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from config import SEED  # noqa: E402
from data import build_splits  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    paths = build_splits(seed=SEED)
    import pandas as pd

    print()
    total = 0
    for name, path in paths.items():
        df = pd.read_parquet(path, columns=["label"])
        total += len(df)
        print(f"  {name:11s} {len(df):6d} rows  {int(df.label.sum()):5d} positive "
              f"({df.label.mean():.1%})  -> {path.name}")
    print(f"  {'total':11s} {total:6d} rows")


if __name__ == "__main__":
    main()
