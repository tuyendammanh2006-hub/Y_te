# Strict V4 experiment plan and release gate

This is a proposed execution protocol, not a report of completed experiments. Run from project root, capture stdout/stderr, source hashes, environment lock and artifact manifest. Do not replace legacy result tables until all release gates pass.

## Stage 0 — provenance and estimand freeze

1. Obtain original source files, citation, license, release date, data dictionary and transformation lineage for each Kaggle dataset. If not obtained, keep dataset as unverified public benchmark.
2. Define target population, index time, prediction horizon, endpoint, measurement timing, units, and predictors available at index time for each disease/track.
3. Diabetes: verify age unit/range, source-label generation, assay type, fasting status, diagnosis timing, and whether HbA1c/glucose participated in label generation. If unverifiable, Full remains a contemporaneous label-proxy task, not prognosis.
4. Cardio: reproduce cleaned output from raw with a versioned script and row-level disposition log.
5. NHANES: replace teaching resample with original CDC cycle data and design variables before making population or external-validation claims. If not feasible, remove NHANES-derived data from external-validation claims and retain only as exploratory appendix.

## Stage 1 — strict repeated nested CV

Six original configurations (five repeats except Hypertension per historical profile) under strict_v3:

```bash
python src/repeated_nested_cv.py --disease cardio --mode research --track full --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease cardio --mode research --track screening --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease diabetes --mode research --track full --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease diabetes --mode research --track screening --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease hypertension --mode research --track full --cleaning-policy strict_v3 --no-resume
python src/repeated_nested_cv.py --disease hypertension_nhanes --mode research --track full --cleaning-policy strict_v3 --no-resume
```

Validate expected repeats/folds, all baselines on identical outer folds, no preprocessing leakage, and no incomplete checkpoint. Preserve the original legacy namespace.

## Stage 2 — exact-profile grouped sensitivity

Run same configurations with:

```bash
--cleaning-policy strict_v3 --grouping-strategy exact_feature_vector --no-resume
```

This keeps identical predictor vectors together in both outer and inner CV. It is not person-, family-, clinic-, or time-level splitting. Compare the grouped estimates with ordinary strict_v3 estimates and report differences, fold feasibility, and groups with conflicting labels. Do not remove conflicting labels.

## Stage 3 — unified downstream evaluation

Use a single frozen strict artifact version and pre-specified evaluation data:

- Discrimination: ROC-AUC, PR-AUC, prevalence, sensitivity, specificity, PPV/NPV at pre-specified threshold, confidence intervals.
- Calibration: calibration-in-the-large, calibration slope, reliability curve with uncertainty, Brier and log loss; ECE supplementary only.
- Decision utility: DCA only where a clinician-defined action and threshold range are defendable; otherwise exploratory.
- Fairness: subgroup sample size, event count, prevalence, calibration, sensitivity/FNR/FPR, and uncertainty; specify intersectional groups only when sample size allows.
- Robustness: pre-specified perturbations; clearly distinguish synthetic stress tests from real distribution shift.
- Conformal: separate calibration/test hashes, coverage with interval, average set size, singleton/ambiguous/empty-set rates; do not claim conditional coverage.
- Explainability: SHAP attribution, not causal explanations; stability across folds/seeds should be reported if computed.

## Stage 4 — independent validation design

For future validation, acquire an independent cohort with harmonized endpoint, predictor measurement and index time. Estimate required sample size to achieve precision for calibration, discrimination, and clinical utility using prediction-model-specific sample-size methods. Avoid generic rules such as “100 events” as the sole justification. If using NHANES, follow CDC/NCHS cycle-specific weights, strata, PSU, and analytic guidelines; preserve complex survey design and uncertainty.

## Stage 5 — software and reporting release gate

1. Freeze one Python environment/container and dependency lockfile.
2. Record source hashes, config hash, seeds, split membership, package versions, git commit, run timestamp, and artifact lineage.
3. Run full tests including optional dependencies in the target environment; separately record targeted and full-suite results.
4. Two reviewers independently complete PROBAST+AI domain assessments; resolve disagreements and preserve rationale.
5. Complete TRIPOD+AI reporting checklist. Use STARD-AI only if a diagnostic-accuracy design is actually performed; use DECIDE-AI only after early live clinical workflow evaluation.
6. Ensure ZIP, tables, DOCX and PDF are generated from the same frozen version.

## Release gate

Strict model metrics may be reported only after all six relevant strict runs and validation artifacts pass integrity checks. Grouped sensitivity results are reported separately. No report may label the current NHANES package resample as independent external validation or call the project clinically validated.
