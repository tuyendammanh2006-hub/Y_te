# Y_te_v2 — Research Prototype for Auditable Health-ML Evaluation

> **Research prototype only.** This project is not a medical device and must not be used for diagnosis, treatment, triage, or individual clinical decisions.
>
> **Start here: `NCKH_RESEARCH_STORY_VN.md`** (central research question, four findings, known limitations, defense Q&A, slide outline).
>
> **V6/V7 status (updated 03 Dec 2026) — authoritative status: `reports/revision_v6_execution/EXECUTION_STATUS_V6.md`; deep-dive analyses: `reports/revision_v7_deepdive/`; AIESI manuscript: `AIESI_2027_Bai_bao_Y_te.docx`.** Full 5×5×3×5 benchmark (`strict_v3`) is **COMPLETE for all 6/6 tasks** (`FULL_BENCHMARK_V6_SUMMARY.csv`: NHANES CDC `0.7378`, Cardio Screening `0.7908`, Cardio Full `0.8016`, Diabetes Screening `0.8304`, Diabetes Full `0.9787`, Hypertension Kaggle `0.4988`). Diabetes Full uses HbA1c/glucose and is not a screening result. All 8 original CDC XPT files (`DEMO/BMX/BPX/BPQ` for 2009–2010 and 2011–2012) have been hashed (`data/raw/XPT_MANIFEST.json`), 6 `DEMO/BMX/BPX` files reconciled 100% by `SEQN` (`reports/revision_v6_execution/XPT_RECONCILIATION.json`), and BPQ sensitivity added (`reports/revision_v6_execution/NHANES_BPQ_ENDPOINT_SENSITIVITY.csv`); the added external check is a cycle-held-out NHANES analysis, not an independent non-NHANES cohort. The V5/V4 notes below are retained as historical context.
>
> **Current revision: V5 (29 Nov 2026).** The new primary NHANES source is the user-supplied CDC 2009–2012 merged extract `data/raw/nhanes_cdc_2009_2012.csv`, replacing the old R-package teaching resample for V5. The V5 release completed a single-runtime quick diagnostic matrix of 12 Nested-CV runs (6 tasks × legacy/strict), 7 grouped sensitivity runs, 6 Split Conformal locked-test runs, 6 fairness/robustness outputs, and Holm adjustment over two predeclared comparison families. These Nested-CV estimates are **not** the full five-model research benchmark. NHANES endpoint is single-exam measured elevated BP, not confirmed clinical hypertension; component XPT lineage and BPQ diagnosis/treatment variables remain incomplete.
>
> The V5 execution record and limitations are authoritative in `reports/revision_v5_execution/EXECUTION_STATUS_V5.md`, `EXPERIMENT_RESULTS_SUMMARY_V5.md`, and `EXECUTION_MANIFEST_V5.json`. The prior V4 material below is retained as historical context and must not override the V5 status/results.

## 1. Research purpose

Y_te_v2 studies how data quality, endpoint construction, leakage risk, model selection, calibration, prediction-set uncertainty, subgroup performance, and robustness affect the interpretation of machine-learning results on public health datasets.

The central research question is not simply which model obtains the highest ROC-AUC. It is whether the available data and endpoint support a defensible claim, and how much value a selected model adds over simple baselines.

## 2. Dataset inventory and scope

| Dataset | Observations used by legacy pipeline | Research role | Important limitation |
|---|---:|---|---|
| Cardio | 68,699 | Retrospective cardiovascular classification; Full and Screening tracks | The original source and label-generation workflow are not fully documented in the package |
| Diabetes | 96,128 | Retrospective diabetes classification; Full and Screening tracks | HbA1c and blood glucose are close to the disease definition; Full-track AUC is not evidence of early-risk prediction |
| Hypertension Kaggle | 174,982 | Label-validity and negative-result case study | The endpoint is poorly aligned with measured SBP/DBP; legacy AUC is approximately 0.50 |
| NHANES-derived | 4,177 | Project-derived hypertension endpoint based on measured BP | This is not a clinically adjudicated endpoint or an independent external validation cohort; survey design/weights are not retained in the resampled file |

The counts above refer to the legacy pipeline and current model artifacts. The file `nhanes_raw.csv` is an educational package resample, explicitly not suitable as a research database per its R package documentation. Project-level ID de-duplication removes 2,646 of 7,481 adult rows (35.37%) in this file and does not recover the original NHANES design. Source details for the three Kaggle datasets remain unverified; do not infer uploader, URL, license, cohort or label rule from a filename.

## 3. Cleaning policies: reproducibility versus sensitivity analysis

`src/data_pipeline.py` supports two explicit policies:

- `legacy_v2`: retains the historical transformation used to create the existing model, calibration, conformal, fairness, and robustness artifacts. This remains the default to avoid silently changing the meaning of previous results.
- `strict_v3`: a stricter sensitivity policy. For Diabetes, it does not clip source ages below 1 to 1. The 11 exact duplicates were produced by the legacy age-clipping transformation; strict_v3 avoids creating those artificial duplicates (it does not reduce the 96,128-row count). For NHANES-derived data, it removes records with non-positive systolic or diastolic blood pressure before deriving the project endpoint.

Observed impact of the new policy:

| Dataset | Legacy N | Strict N | Change |
|---|---:|---:|---|
| Cardio | 68,699 | 68,699 | No row-count change |
| Diabetes | 96,128 | 96,128 | Legacy age clipping created 11 post-transform duplicate rows; strict_v3 preserves source age and avoids creating them. 910 rows with source age <1 remain and need source/cohort clarification |
| Hypertension Kaggle | 174,982 | 174,982 | No row-count change |
| NHANES teaching-resample | 4,177 | 4,158 | 19 complete-case records with non-positive BP removed before project endpoint derivation; this is not a CDC original/research-ready cohort |

The strict-v3 change is an audit/sensitivity update, not a clinical correction. Retained Diabetes ages below 1 are not assumed to be clinically valid; they are no longer silently overwritten. All model metrics published in this release still come from `legacy_v2`.

Audit outputs:

- `reports/revision_v4/DATA_INTEGRITY_AUDIT.md`
- `reports/revision_v4/data_integrity_audit.json`
- `reports/revision_v4/cleaning_policy_manifest.json`

## 4. Existing model results — legacy_v2 snapshot

The following values are reproduced from the project SSOT artifacts dated 28 Nov 2026. They are not strict-v3 results.

| Dataset / track | ROC-AUC | 95% corrected CI | Average Precision | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| Cardio Full | 0.8016 | 0.7976–0.8056 | 0.7829 | 0.1804 | 0.0094 |
| Cardio Screening | 0.7908 | 0.7863–0.7953 | 0.7735 | 0.1855 | 0.0097 |
| Diabetes Full | 0.9787 | 0.9774–0.9800 | 0.8867 | 0.0560 | 0.0861 |
| Diabetes Screening | 0.8302 | 0.8251–0.8353 | 0.3149 | 0.1753 | 0.2732 |
| Hypertension Kaggle Full | 0.4990 | 0.4944–0.5035 | 0.7185 | 0.2394 | 0.1755 |
| NHANES-derived Full | 0.7270 | 0.7118–0.7423 | 0.5491 | 0.2120 | 0.1209 |

### Interpretation guardrails

1. **Diabetes Full:** HbA1c/glucose are close to common diagnostic criteria. The high AUC may reflect reconstruction of an endpoint partly encoded in the predictors. Do not call this early screening or prospective risk prediction.
2. **Diabetes Screening:** ROC-AUC is lower (`0.8302` legacy / `0.8304` strict_v3) and raw probability calibration is poor (`ECE = 0.2732` in the legacy snapshot and `0.2733` raw in V7 before recalibration to `0.0064`), so uncalibrated probabilities must not be interpreted as absolute risks.
3. **Hypertension Kaggle:** ROC-AUC 0.4990 means the selected model did not discriminate meaningfully. Do not claim the dataset is random or synthetic; the available evidence supports endpoint inconsistency, not its origin.
4. **NHANES-derived:** This endpoint is derived by the project from measured blood pressure. The file is resampled and does not preserve the complex survey design/weights. It is not a clinical validation cohort for the other datasets.
5. **Fairness, robustness, SHAP, recourse, and embeddings** are exploratory analyses, not evidence of causal effects or clinical safety.

## 5. Baseline comparison and grouped evaluation

The current analysis compares nested-selected models with simple baselines including Majority, Age-only, and Age+BMI Logistic Regression. The key comparison is the paired AUC difference on the same outer folds, with Nadeau–Bengio corrected intervals and Holm adjustment within each dataset.

The existing Group CV is a one-model diagnostic for exact/rounded feature-vector overlap; it is not part of the nested inner model-selection loop, and it is not patient-level grouping. The strict_v3 profile audit finds substantial repeated predictor profiles, particularly in Diabetes Screening, including profiles with conflicting labels. V4 adds `--grouping-strategy exact_feature_vector` to apply StratifiedGroupKFold in both inner and outer nested-CV loops as a sensitivity analysis; this is not a patient-level split. Neither repeated profiles nor conflicting labels establish duplicate people; do not drop them without source IDs. A group-aware nested-CV sensitivity analysis is required before concluding exact-profile overlap does not materially alter model selection or performance.

Detailed results and claim boundaries are in:

- `reports/final_report.md`
- `reports/STATISTICAL_VALIDATION.md`
- `reports/THREATS_TO_VALIDITY.md`
- `reports/revision_v4/REPORTING_CLAIM_LEDGER.md`

## 6. Running the project

Install core dependencies:

```bash
python -m pip install -r requirements.txt
```

Cleanlab is an optional dependency for the Cleanlab-based label-noise comparison test/tooling:

```bash
python -m pip install -r requirements-research.txt
```

Run the strict-v3 sensitivity audit (from the project root):

```bash
python src/revision_tools/research_integrity_audit.py
```

Example strict-v3 nested CV run:

```bash
python src/repeated_nested_cv.py --disease cardio --mode research --track full --cleaning-policy strict_v3 --no-resume
```

The deep research review, evidence ledger, and full strict/grouped run plan are documented in `reports/revision_v5/LITERATURE_AND_BIAS_REVIEW_V4.md`, `reports/revision_v5/CLAIM_EVIDENCE_LEDGER_V4.md`, and `reports/revision_v5/NEXT_RUN_PLAN_V4.md`. Strict results are written to an isolated namespace (`research_strict_v3`) so they do not overwrite legacy artifacts.

Launch the Streamlit research dashboard:

```bash
python -m streamlit run app/main.py
```

## 7. Testing and verification status

- Full `pytest -q -rs` (verified 03 Dec 2026 in Python 3.12.7 with `cleanlab` installed): **258 passed, 7 skipped** (skips are environment-conditional: 1 `pyreadstat` test — verified separately on Python 3.14 via `scripts/restore_nhanes_xpt_bpq.py` — plus 6 optional tests for un-baked `hypertension_nhanes_cdc` model/CV/card artifacts). Checks code, data integrity, provenance, pipeline, nested CV, split conformal, statistical tests, and Streamlit dashboard pages. Also verified via `src/reporting/validation.py` (`PASS`, 0 errors, 0 stale artifacts).
- Python compile check: `python -m compileall -q src scripts app tests` passed.
- Historical verification records (`226 passed` on 28 Nov 2026 in V2; `96 passed` targeted suite in V5; `46 passed` in V4) are retained as provenance of earlier milestones.

## 8. Reproduction and release files

- `reports/final_report.md` — rewritten research report with source-traceable metrics and limitations.
- `reports/THREATS_TO_VALIDITY.md` — structured limitations and bias assessment.
- `reports/revision_v4/REVISION_CHANGELOG.md` — code/report change log.
- `reports/revision_v4/REPORTING_CLAIM_LEDGER.md` — claims, evidence, and prohibited overinterpretations.
- `reports/revision_v4/NEXT_RUN_PLAN.md` — archived V3 strict-v3 plan; see `reports/revision_v5/NEXT_RUN_PLAN_V4.md` for the updated strict + grouped sensitivity protocol.
- `submission/Y_te_v2_AIESI_2027_Bao_cao_viet_lai_V3.docx` — rewritten Word manuscript with figures and tables.

## 9. Deep audit findings (Revision V4)

`reports/revision_v5/DEEP_RESEARCH_AUDIT_V4.md` and `deep_research_audit_v4.json` were generated from the local raw files and result artifacts. Key findings:

- Exact repeated feature profiles in strict_v3 account for 30.60% of Diabetes Screening rows; 14.31% of rows belong to repeated profiles that contain both outcome labels. These are profile-level statistics, not person-duplicate rates.
- In the NHANES package resample, 2,133 IDs repeat; after restricting to adults, keep-first-ID de-duplication removes 2,646/7,481 rows (35.37%). The input is not the original CDC data or a research-ready cohort.
- The six repeated nested CV jobs were run in two different Python/scientific package environments; Cardio Screening used Windows/Python 3.12.7 while the other five used Linux/Python 3.12.3.
- Calibration/fairness/robustness, conformal and repeated-Nested-CV artifacts were produced at different dates and via different split schemes; they must not be described as one locked common evaluation.
- _(Historical V4 note)_ Prior to V6/V7, `strict_v3` metrics and group-aware nested CV had not yet been run; they were subsequently executed in V5 (`quick_strict_v3` + grouped sensitivity) and V6 (`research_strict_v3` 5×5×3×5 full benchmark, 6/6 complete).

Run the reproducible audit:

```bash
python src/revision_tools/deep_research_audit_v4.py
```

## 10. Essential scientific limitations

This package does not yet contain a prospective clinical study, a locked independent cohort with harmonized endpoint definitions, complete Kaggle source provenance, or regenerated standalone single-split strict-v3 dashboard `.pkl` artifacts (while the primary 6/6 strict-v3 `5×5×3×5` repeated nested CV benchmark and cycle-held-out evaluation are complete in V6). The project therefore supports a methodological research prototype and data-quality case study, not clinical deployment or claims of validated diagnostic performance.
