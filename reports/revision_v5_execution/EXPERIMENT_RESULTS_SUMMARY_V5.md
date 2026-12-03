# V5 experiment results — source of truth

This file summarizes the actual V5 artifacts. The formal manuscript is `submission/Y_te_v2_AIESI_2027_Bao_cao_thuc_nghiem_V5.docx`. All Nested CV results below are **quick diagnostic estimates**, not the full five-model research benchmark.

## Strict V3 Repeated Nested CV (2 repeats × 3 outer × 2 inner; LR + LightGBM; seed 42)

| Task | N | AUC (NB approx. 95% CI) | AP (NB approx. 95% CI) | Brier (NB approx. 95% CI) | Slope (NB approx. CI) | CIL (NB approx. CI) |
|---|---:|---:|---:|---:|---:|---:|
| Cardio Full | 68,699 | 0.7981 [0.7908, 0.8055] | 0.7794 [0.7706, 0.7885] | 0.1821 [0.1787, 0.1855] | 0.9384 [0.8891, 0.9885] | -0.0200 [-0.0400, -0.0001] |
| Cardio Screening | 68,699 | 0.7827 [0.7722, 0.7933] | 0.7643 [0.7526, 0.7765] | 0.1908 [0.1868, 0.1948] | 0.9980 [0.9052, 1.0933] | -0.0200 [-0.0449, 0.0049] |
| Diabetes Full | 96,128 | 0.9761 [0.9743, 0.9780] | 0.8774 [0.8706, 0.8844] | 0.0483 [0.0464, 0.0501] | 0.7470 [0.6980, 0.7992] | -1.9396 [-1.9913, -1.8881] |
| Diabetes Screening | 96,128 | 0.8302 [0.8269, 0.8334] | 0.3125 [0.3031, 0.3227] | 0.1760 [0.1741, 0.1778] | 0.9432 [0.9166, 0.9702] | -2.3531 [-2.3752, -2.3310] |
| Hypertension Kaggle | 174,982 | 0.4993 [0.4899, 0.5078] | 0.7181 [0.7105, 0.7248] | 0.2473 [0.2443, 0.2503] | -0.0090 [-0.5746, 0.3890] | 0.9022 [0.8647, 0.9397] |
| NHANES CDC 2009–2012 | 11,335 | 0.7375 [0.7245, 0.7504] | 0.5595 [0.5392, 0.5816] | 0.2086 [0.2035, 0.2137] | 0.9507 [0.8439, 1.0622] | -0.5318 [-0.5673, -0.4964] |

## Comparison of legacy_v2 and strict_v3 (quick diagnostic only)

| Task | N legacy | N strict | AUC legacy | AUC strict | Δ AUC |
|---|---:|---:|---:|---:|---:|
| Cardio Full | 68,699 | 68,699 | 0.798093 | 0.798093 | +0.000000 |
| Cardio Screening | 68,699 | 68,699 | 0.782658 | 0.782658 | +0.000000 |
| Diabetes Full | 96,128 | 96,128 | 0.976115 | 0.976115 | +0.000000 |
| Diabetes Screening | 96,128 | 96,128 | 0.830165 | 0.830166 | +0.000001 |
| Hypertension Kaggle | 174,982 | 174,982 | 0.499269 | 0.499269 | +0.000000 |
| NHANES CDC 2009–2012 | 11,428 | 11,335 | 0.737370 | 0.737452 | +0.000082 |

## Grouped exact-feature sensitivity

| Task | Stratified AUC (2 repeats) | Grouped AUC (1 repeat) | Δ grouped |
|---|---:|---:|---:|
| Cardio Full | 0.798093 | 0.795549 | -0.002543 |
| Cardio Screening | 0.782658 | 0.782751 | +0.000093 |
| Diabetes Full | 0.976115 | 0.976053 | -0.000062 |
| Diabetes Screening | 0.830166 | 0.830096 | -0.000070 |
| Hypertension Kaggle | 0.499269 | 0.499016 | -0.000253 |
| NHANES CDC 2009–2012 | 0.737452 | 0.737505 | +0.000053 |

NHANES CDC participant-ID grouping (`SEQN`) is an additional seventh grouped run. `SEQN` is unique, so its partition is identical to ungrouped CV; this does not validate repeated-person leakage in other datasets.

## Conformal / locked test / fairness / robustness

Six strict split-conformal runs use train/calibration/test = 60/20/20. The selected algorithm is chosen using inner CV only on train; the conformal quantile is estimated from calibration; the test set remains locked. The per-task JSON files report empirical marginal coverage, class-conditional coverage (descriptive only), mean set size, singleton/ambiguous/empty-set fractions and abstain rates. Locked predictions, split indices, fairness tables, calibration plots and simulated robustness outputs are retained in `reports/revision_v5_execution/conformal/`. The consolidated subgroup table is `submission/SUPPLEMENTARY_FAIRNESS_SUBGROUPS_V5.csv`.

## Multiple comparisons

Holm adjustment was recomputed over two predeclared families: 12 LightGBM-vs-Logistic comparisons and 36 nested-selected-vs-three-baselines comparisons. Since the underlying quick Nested CV has only six outer-fold estimates and Nadeau–Bengio inference is approximate, all p-values remain exploratory, not confirmatory.

## NHANES CDC endpoint

The replacement NHANES CDC merged user-supplied extract has 20,293 rows and 112 columns; `SEQN` is unique. The primary strict endpoint is adult MEC participants with at least two valid paired BP measurements, mean SBP ≥130 mmHg or DBP ≥80 mmHg. N=11,335, events=4,204; WTMEC4YR weighted prevalence 34.11% (Taylor 95% CI 32.33–35.89; 29 strata, 62 masked PSU, df=33). DBP=0 is retained where valid under the BPX codebook. This is single-exam measured elevated BP, not confirmed hypertension diagnosis. BPQ questionnaire variables and raw component XPT/merge code are not present, so lineage and diagnosis/treatment endpoint remain incomplete.

## Execution limitations

- Quick Nested CV uses 2 candidate models, 2 repeats, 3 outer folds and 2 inner folds. It is not the required five-model, 5 outer × 3 inner × 5 repeats research benchmark.
- Grouped exact-feature runs use one repeat and are sensitivity analyses; participant ID is available only for the new NHANES file.
- Locked-test bootstrap CIs for NHANES model performance and subgroup rows are participant-bootstrap/Wilson, not survey-design-based. Survey-weighted model-performance estimands were not computed.
- Synthetic MCAR/noise perturbations are simulated stress tests; cycle differences are observed within-source period heterogeneity, not external validation.
- The full `pytest` suite timed out; only the targeted 96-test suite passed. Docker and R were unavailable; a portable Python lockfile is included.
