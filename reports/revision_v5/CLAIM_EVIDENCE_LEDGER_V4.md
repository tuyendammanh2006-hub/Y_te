# Claim–evidence ledger — Y_te_v2 V4

Use this ledger when editing the abstract, discussion, slides, or oral defense.

| Proposed claim | Evidence available | Status | Safe wording |
|---|---|---|---|
| Y_te_v2 is a clinically validated decision-support system | No prospective or clinician workflow study | Not supported | Research prototype / retrospective ML methods framework |
| Diabetes Full AUC 0.9787 indicates early risk prediction | Full features include HbA1c/glucose and source label generation is unverified | Not supported | High discrimination in the legacy benchmark; diagnostic-proxy and timing concerns prevent a prognosis claim |
| Diabetes Screening is ready for community screening | AUC 0.8302; baseline improvement +0.0177; repeated profiles and mixed labels | Not supported | Retrospective screening-feature experiment requiring grouped validation and label/provenance review |
| Hypertension Kaggle model works | AUC 0.4990, confidence interval includes 0.5 | Contradicted by current metrics | Near-chance discrimination; useful as a label/data-quality case study |
| NHANES results externally validate hypertension model | Local source is educational resample; no CDC survey design/weights | Not supported | Exploratory analysis on NHANES-package resample; not an independent external validation |
| Strict_v3 improves clinical performance | Cleaning policy implemented and tested, model retraining not run | Not evaluated | Data-policy sensitivity change implemented; predictive effect is unknown pending retraining |
| Group-aware nested CV solves patient leakage | Only exact predictor-profile grouping; no verified patient IDs | Not supported | A group-aware sensitivity option has been implemented; patient-level leakage remains unassessed |
| The model is fair | Current metrics are snapshots, one threshold, limited subgroup uncertainty | Not supported | Preliminary descriptive subgroup audit; additional powered evaluation required |
| Conformal guarantees every person's correctness | Split conformal marginal coverage under exchangeability | Not supported | Marginal coverage guarantee under assumptions; not conditional or individual correctness |
| Gaussian/noise stress test proves real-world robustness | Synthetic perturbations only | Not supported | Sensitivity under specified synthetic perturbations |
| SHAP identifies causal risk factors | SHAP model attribution only | Not supported | Predictive feature attribution, not causal inference |
| 46 tests passed means whole project validated | Targeted tests only; full suite not completed because Cleanlab dependency missing | Not supported | 46 targeted tests passed; full suite remains unverified in this environment |

## Release language

Use “associated with”, “predictive attribution”, “legacy benchmark”, “exploratory”, “proxy endpoint”, “sensitivity analysis”, and “requires external validation”. Avoid “diagnoses”, “prevents”, “clinically proven”, “generalizes to the population”, “fair”, “robust in practice”, and “causes” unless new evidence is generated.
