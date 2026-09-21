# Disease-level drug approval forecasting

Code, data and trained models for *Disease-level drug approval forecasting from trial-agnostic
public data*.

The question: can eventual FDA approval be forecast for a specific drug–disease program using
only information available before human trials begin? We built a cohort of 14,134 drug–disease
pairs from ClinicalTrials.gov programs and FDA label documentation, enriched each pair with
molecular, disease, target, pathway and ADMET features, trained gradient-boosted models on
programs starting through 2019, and evaluated on the 2,637 programs that started afterwards.
The released models are the feature-set configurations reported in the paper; the
molecule + disease configuration is the one served by the public web tool.

## Usage

```bash
pip install -r requirements.txt

# score one molecule against one indication with the served model
python src/predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --icd10 C50.9

# verify a reported number: evaluate a released model on the held-out test set
python src/evaluate.py --model models/full.pkl --test data/test.parquet

# retrain any feature configuration (same pipeline and hyperparameters for every model)
python src/train.py --features molecule,disease
python src/train.py --features all

# retrain all released models and rebuild the feature-ablation table
python scripts/reproduce_main_results.py

# rebuild the train / validation / test files from the source table
python scripts/build_dataset.py

pytest tests/
```

`--features` accepts any comma-separated subset of `molecule, disease, admet, target, pathway`,
or `all`.

## Layout

```
data/
  candidate_detail.parquet    source table: every program, with outcome, features and context
  train.parquet               programs starting ≤ 2019, used to fit everything
  validation.parquet          10% of those, used for early stopping only
  test.parquet                programs starting 2020 onward, held out
models/                       one .pkl per released configuration (molecule_disease.pkl is served)
src/
  config.py                   paths, label policy, feature-set registry, fixed seed
  data.py                     label policy, temporal split, row filter, validation carve
  features.py  encoders.py    featurization
  model.py  calibration.py    XGBoost wrapper; Platt calibration for the served model
  train.py  evaluate.py  predict.py  stratify.py
scripts/                      build_dataset.py, reproduce_main_results.py
tests/                        cohort, determinism and artifact-fidelity checks
```

## Data

One row is one drug–disease program. Each row carries an opaque drug key with the indication
(`candidate_id`), the outcome (`label`), the ICD-10 codes the disease is encoded from
(`icd_codes`), the program start date, the ClinicalTrials.gov intervention name and NCT numbers
it was reconstructed from (`drug_name_raw`, `trial_ids`, `indication`), and the feature columns.

Molecules are released as their ECFP4 + MACCS fingerprint (`molecule_fp`, 2,215 packed bits),
not as structures. The models consume only this fingerprint, so every released model reproduces
exactly on the released data, and `predict.py` computes the same bits from any SMILES you supply.
Drug identifiers are opaque; the drug behind each row is identifiable through its NCT numbers.

`candidate_detail.parquet` keeps all 55,350 source programs, including the unresolved ones the
label policy excludes, so the cohort attrition reported in the paper can be reproduced.

## Citation

[Pending]

## Licence

Code is released under the MIT License (`LICENSE`). The dataset and trained models are released
under CC BY 4.0 (`LICENSE-DATA`), which also lists the upstream sources (ClinicalTrials.gov/AACT,
openFDA, ICD-10-CM, Open Targets, Reactome and ADMET-AI) whose attribution must be preserved.
