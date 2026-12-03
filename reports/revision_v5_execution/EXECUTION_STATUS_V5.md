# V5 — final execution status and release gates

## Environment and provenance freeze

- Runtime used for every V5 model run: Python 3.13.5, Linux x86_64, 3 logical CPUs. OMP, OpenBLAS, MKL, NumExpr, and related thread caps were set to 1.
- `requirements-lock-portable-py313.txt` is the portable pinned-version lock; `requirements-lock-current-py313.txt` preserves the unmodified `pip freeze` snapshot from the runtime. The portable lock removes two container-injected packages (`artifact_tool_v2`, `caas_jupyter_tools`), omits the unrelated `moviepy` package (which conflicts with the runtime Pillow version but is not a project dependency), and normalizes local wheel references to pinned package versions.
- Docker and R were unavailable. No container image was built and R `survey` was not run. `pip check` on the broad preloaded container snapshot reports one unrelated conflict (`moviepy 2.2.1` requires Pillow <12, while Pillow 12.3.0 is installed); `moviepy` is excluded from the portable project lock.
- Release source commit before the final document/manifest-only commits: `9457ba91a26152671dd9394680f54d5c40e06d96`. Individual run JSON records retain their actual commit and dirty-tree state; they were not rewritten after the fact. Most Nested CV and Conformal runs were started from a dirty working tree based on `ce367a2`; source changes were committed unchanged in `9457ba9`. This is not equivalent to execution from a pristine clean checkout.
- Raw input hashes, configuration hashes, split indices, sample order maps, model predictions and artifact hashes are recorded in `EXECUTION_MANIFEST_V5.json` and per-run artifacts.

## NHANES replacement decision

The old R-package `NHANES` teaching resample is archived and is no longer the primary NHANES source. The user-supplied `nhanes_cdc_2009_2012.csv` is the primary CDC-derived merged extract for V5. It has 20,293 rows, 112 columns, unique `SEQN`, two cycles (10,537 in 2009–2010 and 9,756 in 2011–2012), `WTMEC2YR`, `WTMEC4YR`, `SDMVSTRA`, and `SDMVPSU`. `WTMEC4YR` equals 0.5×`WTMEC2YR` for positive-weight rows. Audit: 29 strata, 62 masked PSU, design df=33.

Primary endpoint `survey_measured_elevated_bp_single_exam`: adult MEC participant with at least two valid paired BP readings; mean SBP ≥130 or DBP ≥80. N=11,335; events=4,204; unweighted prevalence=37.09%; WTMEC4YR Taylor weighted prevalence=34.11%, 95% CI 32.33–35.89. DBP=0 is retained where allowed by CDC BPX codebook. The ≥1-reading and ≥3-reading alternatives and 140/90 threshold are retained as endpoint sensitivity analyses.

Important source limitations: this is a merged user-supplied CSV, not a reconstruction from original component XPTs. Component XPT hashes and merge script are absent. BPQ diagnosis/treatment variables (`BPQ020`, `BPQ030`, `BPQ040A`, `BPQ050A`) are absent. Therefore this source can replace the old NHANES package resample for internally analyzed single-exam measured-BP endpoint and weighted descriptive prevalence, but not as an independently reconstructed CDC cohort, confirmed diagnosis endpoint, or external validation of other datasets.

## Completed experiment matrix

1. **Repeated Nested CV:** 12/12 summaries complete — 6 tasks × 2 policies (`legacy_v2`, `strict_v3`). One Python environment, seed 42, 2 repeats, 3 outer × 2 inner folds, 2 candidate algorithms (Logistic Regression and LightGBM), and Majority/Age-only/Age+BMI baselines evaluated on the same outer folds. All runs are quick diagnostic profile, not the required full benchmark.
2. **Metrics:** ROC-AUC, Average Precision, Brier, ECE, calibration slope and calibration-in-the-large. Nadeau–Bengio corrected intervals are explicitly approximate and based on six outer-fold estimates.
3. **Grouped nested sensitivity:** 7/7 summaries complete — exact-feature-profile grouped nested CV for all six strict tasks (one repeat) plus NHANES participant-ID grouping using unique `SEQN`. The latter produces the same partitions because IDs are unique. Exact-feature grouping is not patient-level grouping in datasets lacking reliable participant IDs.
4. **Split Conformal:** 6/6 strict runs complete. Independent train/calibration/locked-test split 60/20/20; seed 20260101; model selection only within train; q-hat only from calibration; no test reuse for fitting. Results include marginal and observed class-wise coverage, mean set size, singleton/ambiguous/empty rates, and abstain policy. Class-wise coverage is descriptive and not a class-conditional conformal guarantee.
5. **Fairness/robustness:** 6/6 strict locked-test outputs complete from the same saved test predictions. Subgroup CSVs report n, events, non-events, prevalence, TPR, FPR, PPV, Brier, ROC-AUC, calibration, and intervals where estimable. Consolidated file: `submission/SUPPLEMENTARY_FAIRNESS_SUBGROUPS_V5.csv`. NHANES subgroup intervals are participant-bootstrap/Wilson, not survey-design-based. Simulated MCAR/Gaussian-noise stress tests are separated from observed cycle heterogeneity.
6. **Multiple testing:** Holm correction across the two prespecified families: 12 LightGBM-vs-Logistic and 36 nested-selected-vs-three-baselines comparisons. Given quick-profile fold count and approximate Nadeau–Bengio tests, results remain exploratory.

## Test status

- Targeted command covering data pipeline, NHANES source audit, grouped nested CV, repeated nested CV, Split Conformal, statistical tests, config and reproducibility manifest: **96 passed**.
- Python `compileall` for source/test code: passed (see run verification record).
- Full `pytest -q` was attempted but timed out; it is not claimed as passed. The older V2 count of 226 passed belongs to a separate historical environment and is not a V5 test result.

## Not completed / not claimable

- Full five-model research benchmark: 5 outer × 3 inner × 5 repeats. A high-cost full NHANES run timed out before all folds; no official full benchmark is claimed.
- Re-execution from a pristine clean checkout with every run JSON recording `git_dirty_at_start=false`. The run files accurately retain historical runtime metadata.
- Survey-design-based model-performance and fairness intervals for NHANES; only weighted descriptive endpoint prevalence uses Taylor linearization.
- External cohort validation, original component XPT lineage reconstruction, BPQ diagnosis/treatment endpoint, prospective clinical workflow or clinical utility study.

## Reproduction pointers

- `requirements-lock-portable-py313.txt` — portable dependency lock.
- `requirements-lock-current-py313.txt` — exact pip-freeze snapshot from runtime.
- `reports/revision_v5_execution/EXECUTION_MANIFEST_V5.json` — raw hashes, commit metadata, seeds, split hashes, environment and outputs.
- `reports/revision_v5_execution/EXPERIMENT_RESULTS_SUMMARY_V5.md` — compact result source of truth.
- `reports/revision_v5_execution/NHANES_CDC_SOURCE_AUDIT_V1.json` and `NHANES_CDC_ENDPOINT_SENSITIVITY.csv` — new NHANES audit.
- `reports/experiments/repeated_nested_cv/` — Nested CV summaries and split/prediction arrays.
- `reports/revision_v5_execution/conformal/` — Conformal, locked predictions, subgroup, calibration and simulated robustness outputs.
- `submission/SUPPLEMENTARY_FAIRNESS_SUBGROUPS_V5.csv` — consolidated subgroup output.
