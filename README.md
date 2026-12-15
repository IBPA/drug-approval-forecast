# Prioritizing drug development programs through disease-specific FDA approval prediction

Code, data and trained models for *Prioritizing drug development programs through
disease-specific FDA approval prediction*.

The question: can disease-specific FDA approval outcomes be predicted for a drug–disease program
using feature types potentially obtainable before clinical testing? (Contemporary features are
used; historical information snapshots are not reconstructed.) We built a cohort of 14,134
drug–disease pairs from ClinicalTrials.gov programs and FDA label documentation, enriched each pair with
molecular, disease, target, pathway and ADMET features, trained gradient-boosted models on
programs starting through 2019, and evaluated on the 2,637 programs that started afterwards.
The released models are the feature-set configurations reported in the paper; the full and
molecule + disease models ship Platt calibrators, and the calibrated molecule + disease model is
the one served by the public web tool.

## Usage

```bash
pip install -r requirements.txt

# score one molecule against one indication with the served model
python src/predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --icd10 C50.9

# verify a reported number: evaluate a released model on the held-out test set
python src/evaluate.py --model models/full.pkl --test data/test.parquet

# disease prioritization: rank each test-set drug's candidate diseases (top-k, ROC-AUC, MAP, MRR)
python src/disease_prioritization.py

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

Disease prioritization is evaluated on all mixed-outcome drugs in the temporal test set; the
manuscript's estimates use drug-held-out cross-validation on TxGNN-scorable pairs, so values differ.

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
  model.py  calibration.py    XGBoost wrapper; Platt calibration (full, molecule + disease)
  train.py  evaluate.py  predict.py  stratify.py  disease_prioritization.py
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

`candidate_detail.parquet` keeps all 55,350 source programs (the cohort after the SMILES
availability filter), including the unresolved ones the label policy excludes, so the cohort
attrition reported in the paper can be reproduced from that stage onward. Its `outcome` column is
`Approved` (the disease matches an FDA-approved label indication), `Unapproved` (no matching
approval and no ClinicalTrials.gov update for more than two years before the 2026-04-15 cutoff;
this does not establish efficacy failure) or `Ongoing` (unresolved, excluded from evaluation).

## Citation

[Pending]

## Licence

Code is released under the MIT License (`LICENSE`). The dataset and trained models are released
under CC BY 4.0 (`LICENSE-DATA`), which also lists the upstream sources (ClinicalTrials.gov/AACT,
openFDA, ICD-10-CM, Open Targets, Reactome and ADMET-AI) whose attribution must be preserved.
