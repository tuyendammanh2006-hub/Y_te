# V6 — execution status (updated 03 Dec 2026)

This file is authoritative for V6 and records both the initial 29–30 Nov 2026 session and the subsequent completion of Hypertension Kaggle and CDC XPT/BPQ restoration on 30 Nov 2026.

## Environment of execution
The first five tasks (`hypertension_nhanes_cdc`, `cardio_screening`, `cardio`, `diabetes_screening`, `diabetes`) completed their 5 repeats on 29–30 Nov 2026 (`02:19Z`–`06:27Z`) in Python 3.12.3 (1 CPU, 3 GB RAM, `lightgbm 4.7.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `scikit-learn 1.9.1`). Subsequently, `run_full_benchmark_v6.py` was invoked on Windows 11 (Python 3.14.5, `scikit-learn 1.9.0`, `xgboost 3.2.0`, `lightgbm 4.6.0`, `catboost 1.2.10`): an initial resume pass at `15:17Z` hit a `cp1252` `UnicodeEncodeError` on Vietnamese console output and overwrote `configuration.json` environment metadata before `hypertension` (Hypertension Kaggle) ran cleanly with UTF-8 encoding (`15:21Z`–`16:34Z`, 5/5 repeats complete). `src/repeated_nested_cv.py` has now been patched so resuming a completed directory preserves the original `configuration.json`.

## Request 1 — full benchmark (5 models × 5 outer × 3 inner × 5 repeats): 6 of 6 tasks COMPLETE
Policy `strict_v3`, seed 42, models LogisticRegression / RandomForest / XGBoost / LightGBM / CatBoost, plus Majority / AgeOnly / AgeBMI baselines. Note: in `src/train_models.py::make_model()`, LogisticRegression, RandomForest, LightGBM, and CatBoost use balanced class weights (`class_weight="balanced"` / `auto_class_weights="Balanced"`), whereas XGBClassifier uses default unweighted settings (`scale_pos_weight` not set). Hypertension Kaggle ran with `--ignore-overrides` so it also uses all 5 models and 5 repeats.

| Task | Status | Nested-selected ROC-AUC (fold mean, corrected 95% CI) | Selected model over 25 outer folds |
|---|---|---|---|
| NHANES CDC (Full, strict) | COMPLETE 5/5 | 0.7378 (0.7282–0.7474) | LR 20, RF 3, CatBoost 2 |
| Cardio Screening | COMPLETE 5/5 | 0.7908 (0.7861–0.7954) | CatBoost 25 |
| Cardio Full | COMPLETE 5/5 | 0.8016 (0.7976–0.8056) | CatBoost 25 |
| Diabetes Screening | COMPLETE 5/5 | 0.8304 (0.8255–0.8354) | LR 21, CatBoost 4 |
| Diabetes Full | COMPLETE 5/5 | 0.9787 (0.9774–0.9800) | CatBoost 25 |
| Hypertension Kaggle | COMPLETE 5/5 | 0.4988 (0.4949–0.5026) | LightGBM 10, RF 6, XGBoost 5, CatBoost 3, LR 1 |

**Diabetes Full is not a screening result.** Its feature set includes `HbA1c_level` and `blood_glucose_level`, which `config.py` lists as defining features (`screening_status: screening_candidate_only_without_defining_labs`). The 0.9787 AUC reflects diagnostic laboratory values; the screening-appropriate result is Diabetes Screening (0.8304, labs excluded).

Holm-adjusted comparisons (`holm_models_vs_lr_full_v6.csv`, `holm_selected_vs_baselines_full_v6.csv`) cover all 6 completed tasks (**24 model-vs-LR tests, 18 selected-vs-baseline tests**). Selected-model AUC beats AgeBMI_LR in the 5 signal-bearing tasks (+0.0171 NHANES, +0.1222 Cardio Screening, +0.1330 Cardio Full, +0.0180 Diabetes Screening, +0.1663 Diabetes Full; all Holm `p < 0.001`), and does not beat AgeBMI_LR on Hypertension Kaggle (−0.0024, Holm `p = 0.556`). Between algorithms: on NHANES RandomForest and CatBoost match LR (Holm `p = 1.0`) while XGBoost and LightGBM are lower by 0.013–0.014 (Holm `p = 0.015` and `0.002`); on Cardio all four non-LR models are 0.005–0.010 AUC above LR; on Diabetes Screening LR is best or tied with CatBoost (+0.0015, Holm `p = 0.241`). Nadeau–Bengio tests on 25 correlated fold estimates are approximate, so very small p-values on sub-0.01 AUC differences should be read as exploratory.

## Request 2 — original XPT and BPQ: COMPLETE (restored and reconciled)
All 8 original CDC XPT files (`DEMO_F/G`, `BMX_F/G`, `BPX_F/G`, `BPQ_F/G`) are stored in `data/raw/nhanes_xpt/` and hashed in `data/raw/XPT_MANIFEST.json`. `scripts/restore_nhanes_xpt_bpq.py` reconciled all 6 `DEMO/BMX/BPX` components against `data/raw/nhanes_cdc_2009_2012.csv` by `SEQN` (`reports/revision_v6_execution/XPT_RECONCILIATION.json`: `fully_consistent = true`, `0` mismatched columns, `csv_unmatched_with_nonmissing_values = 0`), merged `BPQ020/030/040A/050A` into `data/raw/nhanes_cdc_2009_2012_bpq.csv` (`13,064` rows), and generated Taylor-linearized weighted endpoint sensitivity in `reports/revision_v6_execution/NHANES_BPQ_ENDPOINT_SENSITIVITY.csv`. Note: the primary 6-task ML benchmark still uses the single-exam measured elevated BP label (`34.1%` weighted, `n=11,335`).

## Request 3 — independent cohort: PARTIAL (cycle-held-out, not an independent non-NHANES cohort)
`scripts/evaluate_cycle_external_v6.py` develops on one NHANES cycle and validates on the other, in both directions, for both the `full` and `screening` feature sets (`CYCLE_EXTERNAL_REPORT_V6.md`, `cycle_external/`). Key results: external AUC `0.733–0.739` (LogisticRegression selected in all four runs), `+0.012` to `+0.017` over AgeBMI_LR. Uncalibrated probabilities are over-predicted (`CITL ≈ −0.52 to −0.58`, `ECE ≈ 0.105–0.118`) because LR uses `class_weight="balanced"`; logistic recalibration reduces ECE to `0.035–0.056`. Age-group TPR/FPR gaps are very large at fixed/Youden thresholds. Limit: both cycles belong to the same NCHS program, sampling frame, and protocol (temporal/sample-independent validation, not an independent external clinical cohort).

## V7 addendum
Calibration audit, decision-curve analysis, feature ablation, and label-validity checks (including 20-permutation null check on Hypertension Kaggle) were added in `reports/revision_v7_deepdive/` (`scripts/deep_analysis_v7.py`); see `reports/revision_v7_deepdive/README_V7.md` for single-seed 5-fold/3-fold diagnostic caveats. The focused defense write-up is `NCKH_RESEARCH_STORY_VN.md` and the full manuscript is `AIESI_2027_Bai_bao_Y_te.docx`.
