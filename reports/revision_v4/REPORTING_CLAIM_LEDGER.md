# Reporting Claim Ledger — Revision V3

| Claim | Evidence artifact | Allowed wording | Prohibited wording |
|---|---|---|---|
| Cardio nested AUC 0.8016 | `reports/experiments/repeated_nested_cv/research/cardio/summary.json` | Internal repeated nested CV result | Clinically validated model |
| Cardio ΔAUC +0.1330 vs Age+BMI | Same summary, paired Nadeau–Bengio comparison | Incremental discrimination in this dataset | Guaranteed improvement in hospitals |
| Diabetes Full AUC 0.9787 | `.../research/diabetes/summary.json` | Retrospective endpoint reconstruction with near-defining labs | Early detection / screening evidence |
| Diabetes Screening AUC 0.8302, ECE 0.2732 | summary + `reports/results/model_metrics.json` | Non-lab screening-feature experiment; calibration remains weak | Ready for community deployment |
| Hypertension Kaggle AUC 0.4990 | `.../research/hypertension/summary.json` | Near-chance discrimination; dataset retained as label-quality case study | A valid hypertension prediction model |
| NHANES-derived AUC 0.7270 | `.../research/hypertension_nhanes/summary.json` | Project-derived endpoint experiment on resampled NHANES data | External validation for Cardio/Diabetes |
| strict_v3 Diabetes n=96,128, duplicates 0 | `reports/revision_v4/data_integrity_audit.json` | Cleaning sensitivity result | New model performance after strict cleaning |
| strict_v3 NHANES n=4,158 | same audit | Cleaning sensitivity result | Validated clinical hypertension cohort |
| Group CV overlap reduced to zero | `reports/experiments/group_cv/summary.json` | Exact feature-vector hash grouping reduced exact overlap | Patient-level leakage eliminated |
| Conformal target 90%, observed 88.88–90.64% | `reports/experiments/split_conformal/*_split_conformal.json` | Empirical marginal coverage on one test split | Coverage guarantee per subgroup / site |
| Fairness EOD differences | `reports/experiments/fairness_extended/*.json` | Descriptive OOF subgroup gaps at threshold 0.5 | Proof of fairness or discrimination |
| Robustness noise / MCAR | `reports/experiments/robustness_extended/cardio_robustness_extended.json` | Synthetic perturbation sensitivity on one split | Real-world deployment robustness |
| 226 passed | `reports/revision_v2/final_test_results.json` | Historical software-test result, Python 3.12.7 2026-11-28 | Reconfirmed 226 passes in current environment |
