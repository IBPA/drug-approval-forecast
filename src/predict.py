"""Score a single (molecule, indication) pair with a released model.

    python src/predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --icd10 C50.9
    python src/predict.py --smiles "..." --icd10 C50.9,C50.91 --model models/full.pkl --raw

By default this uses the served molecule+disease model and applies its Platt calibrator; `--raw`
returns the uncalibrated model score. Models other than the served one ship no calibrator, so
their output is always raw and the tool says so.

This is the model only. The deployed web tool additionally overrides the probability to 1.0 / 0.0
when the exact molecule-indication pair already appears in the training data, and reports an
applicability-domain band. Neither is reproduced here.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from config import MODELS_DIR

logger = logging.getLogger(__name__)

DEFAULT_MODEL = MODELS_DIR / "molecule_disease.pkl"


def predict_one(smiles: str, icd_codes: list[str], *, model_path: Path = DEFAULT_MODEL,
                raw: bool = False) -> dict:
    """Probability of eventual approval for one (SMILES, ICD-10 list) pair."""
    from train import load_artifact, score

    artifact = load_artifact(model_path)
    row = pd.DataFrame({
        "smiles": [[smiles] if smiles and smiles.strip() else []],
        "icd_codes": [[c.strip() for c in icd_codes if c and c.strip()]],
    })
    p = float(score(artifact, row, raw=raw)[0])

    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    has_calibrator = artifact.get("calibrator") is not None
    return {
        "probability": p,
        "calibrated": has_calibrator and not raw,
        "model": model_path.name,
        "features": artifact.get("features", []),
        "train_base_rate": artifact.get("base_rate"),
        "smiles_valid": bool(smiles) and Chem.MolFromSmiles(smiles) is not None,
        "n_icd_given": len([c for c in icd_codes if c and c.strip()]),
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smiles", required=True, help="molecule SMILES")
    p.add_argument("--icd10", required=True, help="comma-separated ICD-10 codes, e.g. C50.9,C50.91")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                   help=f"model artifact (default {DEFAULT_MODEL.name})")
    p.add_argument("--raw", action="store_true", help="skip calibration, return the raw score")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.WARNING)
    out = predict_one(args.smiles, args.icd10.split(","), model_path=args.model, raw=args.raw)

    print(f"approval probability  {out['probability']:.4f}"
          f"   ({'Platt-calibrated' if out['calibrated'] else 'raw, uncalibrated'})")
    print(f"model                 {out['model']}  [{','.join(out['features'])}]")
    print(f"training base rate    {out['train_base_rate']:.4f}")
    if not out["smiles_valid"]:
        print("warning: rdkit could not parse this SMILES — the molecule features are all zero")
    if out["n_icd_given"] == 0:
        print("warning: no ICD-10 codes given — the disease features are all zero")


if __name__ == "__main__":
    main()
