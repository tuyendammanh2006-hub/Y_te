# Strict V3 — Next Run Plan

This plan is intentionally staged. Do not update the public-facing result tables until every run has completed and passed validation.

## Stage 0 — freeze inputs

- Verify `data/raw/DATA_PROVENANCE.md` and `PROVENANCE_GAP_TABLE.md`.
- Confirm endpoint descriptions and licenses for Kaggle sources.
- Record source SHA-256 from `data_integrity_audit.json`.

## Stage 1 — rerun Repeated Nested CV under strict_v3

The output namespace is isolated from legacy results. Example commands (run from project root):

```bash
python src/repeated_nested_cv.py --disease cardio --mode research --track full --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease cardio --mode research --track screening --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease diabetes --mode research --track full --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease diabetes --mode research --track screening --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease hypertension --mode research --track full --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease hypertension_nhanes --mode research --track full --cleaning-policy strict_v3 --no-resume
```

## Stage 2 — strict conformal

```bash
python src/split_conformal.py --disease cardio --track full --cleaning-policy strict_v3
python src/split_conformal.py --disease cardio --track screening --cleaning-policy strict_v3
python src/split_conformal.py --disease diabetes --track full --cleaning-policy strict_v3
python src/split_conformal.py --disease diabetes --track screening --cleaning-policy strict_v3
python src/split_conformal.py --disease hypertension --track full --cleaning-policy strict_v3
python src/split_conformal.py --disease hypertension_nhanes --track full --cleaning-policy strict_v3
```

## Stage 3 — rerun dependent analyses

- Calibration and probability metrics on the strict outer-OOF predictions.
- Fairness with subgroup `n`, prevalence and uncertainty intervals.
- Robustness using a pre-specified independent test split.
- SHAP using the strict models and feature schema.
- Rebuild results tables and Model Cards from the strict artifact namespace.

## Stage 4 — release gate

Release strict_v3 results only if:

1. All six CV jobs complete with expected folds/repeats and no split contamination.
2. Baselines use exactly the same outer folds.
3. Metrics and tables are generated from the strict run artifacts, not copied from legacy_v2.
4. Calibration/conformal split hashes are distinct from training and test hashes as designed.
5. The full test suite passes in the target Python environment and environment lock is recorded.
6. The report and ZIP use the same version/hash and the limitations remain explicit.
