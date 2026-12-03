# Revision V4 — deep research, bias audit and grouped-CV implementation

Date: 29 November 2026.

## Implemented in this release
- Corrected NHANES provenance: local file is an educational resample from the R package, not a direct CDC file and not suitable for external-validation or population claims.
- Added analysis of NHANES ID multiplicity and quantified the impact of keep-first-ID filtering; deduplication is explicitly not treated as recovery of survey design.
- Clarified the NHANES-derived endpoint as a survey-measured elevated-BP proxy rather than confirmed hypertension diagnosis.
- Added Diabetes age-strata audit and clarified that source label-generation, assay context, timing, fasting status and cohort age eligibility remain unverified.
- Added exact predictor-profile overlap audit, including profiles with conflicting labels; documented that these are not person-duplicate estimates.
- Added group-aware nested CV support: `StratifiedGroupKFold` is used in both outer and inner loops when `--grouping-strategy exact_feature_vector` is selected. Exact profile grouping is a sensitivity analysis, not participant-level splitting.
- Added claim–evidence ledger, literature/bias review, next-run protocol, and a machine-readable audit.
- Updated report framing from clinical AI system claims to a retrospective methods/data-integrity study.

## Verification
- Targeted tests: 46 passed.
- `python -m compileall -q src tests`: passed.
- The full project suite is not certified in this environment because the optional `cleanlab` package is missing.
- Report rendered to PDF and visually checked as a 20-page document.

## Not implemented / not claimed
- Six strict_v3 repeated nested-CV model runs have not been executed.
- Exact-profile grouped nested-CV experiments have not been executed.
- No participant/family/household/clinic ID has been verified; no person-level grouped evaluation is available.
- No original CDC/NCHS cycle files with survey weights/strata/PSU have been processed.
- Kaggle source provenance/license and label-generation rules remain incomplete.
- No independent clinical cohort or prospective clinical workflow evaluation exists.
- Calibration, fairness, robustness and conformal snapshots remain distinct artifact streams until rerun on one frozen strict model and evaluation protocol.

## Scientific correction
For Diabetes Screening, 30.60% of rows belong to repeated exact predictor profiles; 25.32% are excess rows beyond the first row per profile; 14.31% belong to profiles with conflicting labels. None of these rates estimates duplicate people.
