# Research Methodology Fixes — September 2026

This revision tightens methodological validity without adding new research features.

## Fixed

| Issue | Severity | Status | Verification |
|---|---|---|---|
| Global OOF winner used as official performance after selection | P0 | Fixed in code | Nested outer CV implementation + regression tests |
| Preprocessing isolation across nested folds | P0 | Fixed in code | Nested CV creates a fresh preprocessor per inner/outer fold |
| Cardio recourse could change BMI independently of height/weight | P0 | Fixed in code | BMI is recomputed from height and weight; regression tests added |
| External-validation overclaim | P1 | Documentation corrected | Terminology changed to independent dataset evaluation / re-development |
| NHANES scope overclaim | P1 | Documentation corrected | NHANES-derived educational/resampled scope stated explicitly |
| Conformal guarantee overclaim | P1 | Documentation/code wording corrected | Results described as empirical OOF/CV coverage |
| Composite risk described too close to metabolic-syndrome diagnosis | P1 | Documentation/UI corrected | Renamed Composite Cardiometabolic Risk Indicator |
| Composite probability independence assumption | P1 | Documented | Formula explicitly labeled as independence-assumed exploratory aggregation |
| Recourse described causally | P1 | Documentation corrected | Model-based counterfactual/recourse wording used |
| Fairness threshold methodology | P1 | Preserved and audited | Existing nested threshold fitting retained |
| Diabetes duplicate handling | P1 | Documented | Raw/cleaned counts retained in pipeline/report context |
| README test-count inconsistency | P2 | Updated | Current suite collects 120 tests |

## Important artifact note

The repository contains previously generated model/metric artifacts. The new nested-CV implementation is the source-of-truth methodology, but a full re-training of all large datasets is intentionally not represented as completed merely by changing code. Any final numerical result published as a nested-CV estimate must come from running the updated training scripts and regenerating the dependent reports/artifacts.

## New nested-CV design

For each outer fold, model selection occurs exclusively inside a 3-fold inner CV using the outer-training portion. The selected candidate is then refit on the complete outer-training portion and evaluated once on the outer-validation portion. The pooled outer predictions provide the unbiased estimate of the *model-selection procedure*. A separate full-data CV chooses the final deployment candidate before a 100% refit; that full-data CV is not treated as an unbiased external test estimate.
