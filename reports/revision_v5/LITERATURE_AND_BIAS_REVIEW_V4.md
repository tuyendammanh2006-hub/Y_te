# Literature review and bias-control plan — Y_te_v2 V4

**Review date:** 29 November 2026  
**Scope:** retrospective public-dataset ML methods study; not a clinical deployment or prospective diagnostic-accuracy study.

## 1. Why the framing changes

The project should be evaluated as a study of how data quality, endpoint construction, predictor availability, and validation design influence apparent ML performance and trustworthiness. This framing matches the evidence currently available better than describing the software as a clinically validated multi-disease decision-support system.

The paper's central proposition is:

> Apparent predictive performance is conditional on the data-generating process, endpoint definition, predictor timing, and validation split. A trustworthy evaluation must expose these dependencies rather than optimize a headline AUC in isolation.

## 2. Reporting and risk-of-bias frameworks

### 2.1 TRIPOD+AI

Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378. doi:10.1136/bmj-2023-078378.

Use TRIPOD+AI as a reporting-completeness checklist: target population, data source, outcome, predictor timing, sample size, missing-data handling, model development, internal/external validation, performance with uncertainty, and intended use. Completing a reporting checklist does not itself establish low risk of bias.

### 2.2 PROBAST+AI

Moons KGM, Damen JAA, et al. PROBAST+AI: an updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence. *BMJ*. 2025;388:e082505. doi:10.1136/bmj-2024-082505.

Use PROBAST+AI separately to assess participants/data sources, predictors, outcome, and analysis. The project should obtain two independent assessments and resolve disagreements transparently before submission. In particular, predictor timing and outcome construction are high-risk domains in the current Diabetes and hypertension datasets.

### 2.3 STARD-AI and DECIDE-AI — conditional applicability

Sounderajah V, Guni A, Liu X, et al. Reporting guideline for the early-stage clinical evaluation of decision support systems driven by artificial intelligence: DECIDE-AI. *Nature Medicine*. 2022;28:924–933. doi:10.1038/s41591-022-01772-9.

Sounderajah V, Guni A, Liu X, et al. STARD-AI: reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nature Medicine*. 2025;31:3283–3289. doi:10.1038/s41591-025-03953-8.

Do not claim compliance as though this project were a clinical workflow study or a diagnostic-accuracy study unless the corresponding design is actually undertaken. DECIDE-AI becomes relevant if evaluated in real clinical workflow with intended users. STARD-AI becomes relevant if a proper diagnostic-accuracy design, reference standard, index test, and patient spectrum are established.

## 3. Dataset-specific threats and minimum mitigations

### 3.1 NHANES package resample

The local `nhanes_raw.csv` is sourced from the R package `NHANES` educational resample, not a direct CDC/NCHS cycle extraction. Package documentation distinguishes the 20,293-record `NHANESraw` data from a 10,000-row resampled teaching dataset and warns that the package dataset is not suitable as a research database. The local file has 10,000 rows, 6,779 distinct IDs, and 3,221 rows in excess of one row per ID. Among adults, keeping the first row per ID would remove 2,646/7,481 rows (35.37%). This does not mean those rows are invalid duplicates; the resampling design must be understood. Deduplication cannot reconstruct survey weights, strata, or primary sampling units.

**Mitigation:** obtain original CDC/NCHS cycle files; merge components by SEQN; preserve cycle-specific weights, strata, and PSU; follow the NCHS analytic guidance and combine-cycle weight rules where needed. Until then, call the project outcome `survey-measured elevated blood pressure proxy` and treat this dataset only as an exploratory sensitivity example, not external validation or nationally representative evidence.

Sources: R package `NHANES` documentation (CRAN; accessed 2026-11-29); CDC/NCHS, *NHANES Survey Methods and Analytic Guidelines* (2026).

### 3.2 Hypertension endpoint

The project derives a binary label using a single survey-measured BP record and thresholds around SBP 130 or DBP 80 mmHg. The 2025 AHA/ACC adult high blood pressure guideline recommends averaging at least two careful readings on at least two separate occasions for clinical BP classification and encourages out-of-office measurement to confirm hypertension. A one-visit/single-record proxy is therefore not equivalent to confirmed clinical hypertension.

**Mitigation:** rename the endpoint to measured elevated BP proxy; disclose the exact rule, units, measurement protocol, and number of readings; avoid diagnostic claims. Obtain repeated-visit or adjudicated clinical outcomes for a future validation study.

Source: 2025 AHA/ACC Guideline for Prevention, Detection, Evaluation, and Management of High Blood Pressure in Adults. *Hypertension*. 2025;82:e212–e316. doi:10.1161/HYP.0000000000000249.

### 3.3 Diabetes outcome and predictor leakage

The Diabetes Full feature set includes HbA1c and blood glucose. ADA Standards of Care 2026 define diagnostic pathways using HbA1c, fasting plasma glucose, 2-hour OGTT, or random plasma glucose with classic symptoms/hyperglycemic crisis; absent unequivocal hyperglycemia, confirmation is generally required. The source dataset's label-generation protocol, fasting status, timing, confirmatory tests, and relationship between source label and measured predictors have not been verified. Therefore AUC 0.9787 cannot be interpreted as pre-diagnostic risk prediction or clinical diagnostic accuracy.

**Mitigation:** document source label creation and measurement timing; separate prediction-time covariates from diagnostic criteria; present Full as a contemporaneous classification/label-proxy experiment unless independent timing is established; prioritize Screening for an earlier-risk scenario while still documenting any prior diagnosis variables. Report a feature-ablation sensitivity that removes each diagnostic-proxy feature and quantify the performance change. Do not use a threshold-derived proxy to “validate” labels generated from the same or related measurements.

Source: American Diabetes Association Professional Practice Committee. *Standards of Care in Diabetes—2026*. *Diabetes Care*. 2026;49(Suppl 1):S27–S49. doi:10.2337/dc26-S002.

### 3.4 Diabetes repeated predictor profiles

In the strict-policy audit, 30.60% of Diabetes Screening rows belong to repeated exact predictor profiles; 25.32% are excess rows beyond one row per profile; 14.31% belong to profiles associated with conflicting outcome labels. There are 864 mixed-label profiles; the largest exact profile group contains 176 rows. These are feature-profile statistics, not duplicate-person rates. They suggest the same observed predictors may map to different labels, and random row splitting may put identical profiles into both training and validation folds.

**Mitigation:** retain conflicting-label observations; do not collapse them to majority labels without a source-backed rule. Run a sensitivity analysis with exact feature profiles assigned to a single fold at both inner and outer CV levels. This is not patient-level validation: verified patient, household, clinic, and time identifiers are unavailable.

### 3.5 Cardio raw-to-clean lineage

Audit found 70,000×13 raw rows and 68,723×13 cleaned rows; 1,277 raw IDs are not represented in the cleaned file. It also detected 101 BP pairs with reversed order and 7 negative systolic readings converted to absolute values. The transformation lineage is not sufficiently documented to independently explain every change.

**Mitigation:** rebuild the cleaned file using a single versioned script from raw input; log every row exclusion and transformation with reason codes; preserve before/after IDs; add range and physiological validation tests. Do not retroactively treat an undocumented repair as clinically justified.

### 3.6 Kaggle source provenance

For three Kaggle-sourced datasets, the original dataset URL, uploader, license, collection setting, cohort definition, data dictionary, and label-generation rule are not sufficiently verified in the current package.

**Mitigation:** archive source URL and access date, original data card, license, file checksum, citation, version, and transformation lineage. If source provenance or reuse license cannot be established, describe the data as an unverified public benchmark and do not make claims about representativeness or clinical validity.

## 4. Validation design: required hierarchy

1. **Data integrity:** verify raw hashes, data dictionary, unit consistency, duplicate/profile structure, missingness, physiologic constraints, label rule, and row-level transformation log.
2. **Prediction protocol:** define target population, index time, prediction horizon, endpoint, and exactly which predictors are available at index time before training.
3. **Internal validation:** keep all preprocessing and model selection within the training partition. Use nested CV for selection and estimation; report the actual number of folds/repeats, failed folds, and uncertainty.
4. **Dependence sensitivity:** if participant IDs exist, group by participant (or family/clinic when that is the estimand). In their absence, exact predictor-profile grouped nested CV is only a sensitivity analysis.
5. **External validation:** use a genuinely independent dataset with harmonized population, endpoint, predictors, and timing. Evaluate discrimination, calibration, and clinical utility; quantify uncertainty and consider sample size for precision rather than relying on a universal event-count rule.
6. **Post-model evaluation:** compute calibration, fairness, robustness, and conformal metrics from the same frozen model/split version or explicitly label different analysis streams. Never imply they refer to a single locked model when they do not.
7. **Clinical utility:** decision-curve analysis needs a defensible clinical action and threshold range. Without a clinician-defined action, present DCA as exploratory, not proof of patient benefit.

External validation references:
- Riley RD, Archer L, Snell KIE, et al. Evaluation of clinical prediction models (part 2): how to undertake an external validation study. *BMJ*. 2024;384:e074820. doi:10.1136/bmj-2023-074820.
- Riley RD, Snell KIE, Archer L, et al. Evaluation of clinical prediction models (part 3): calculating the sample size required for an external validation study. *BMJ*. 2024;384:e074821. doi:10.1136/bmj-2023-074821.

## 5. Metric interpretation safeguards

- ROC-AUC measures ranking discrimination, not calibration, diagnostic correctness, or clinical benefit.
- PR-AUC must be interpreted alongside event prevalence and the chosen averaging convention.
- Calibration should include calibration-in-the-large, calibration slope, a reliability plot with uncertainty, Brier score, and ideally log loss; ECE depends on binning and should not stand alone.
- Sensitivity, specificity, PPV, and NPV require a pre-specified threshold and should be reported with confidence intervals and prevalence context.
- Baseline comparisons must use identical outer folds and the same participants; report absolute ΔAUC/ΔAP and uncertainty, not only p-values. Statistical significance is not clinical importance.
- Correct multiple comparisons within a declared family; state exactly which tests belong to each Holm family.
- Conformal prediction provides marginal coverage under exchangeability and a valid calibration procedure, not guaranteed per-patient correctness or subgroup/conditional coverage. Report coverage, set size, singleton/ambiguous/empty-set rates, and the interpretation of abstention.
- Fairness metrics depend on threshold, prevalence, subgroup sample size, and the chosen normative criterion. Report subgroup denominators and uncertainty; do not claim fairness from a single parity metric.
- Synthetic robustness perturbations measure sensitivity to the defined perturbation, not resilience to real-world dataset shift.
- SHAP describes model attribution under its assumptions; it does not establish causality or biological mechanism.

## 6. Current results: what can and cannot be claimed

The existing nested-CV results are historical `legacy_v2` snapshots. They show a strong Diabetes Full AUC, but the diagnostic-proxy risk means this cannot be called pre-diagnostic clinical performance. Diabetes Screening improves over Age+BMI baseline by only +0.0177 AUC: statistically significant in its paired analysis, but modest in absolute magnitude. Hypertension Kaggle AUC is approximately 0.499 and is a negative/diagnostic case for data and label quality, not a successful classifier. NHANES-derived AUC is not external validation because its input is an educational resample and does not preserve the original survey design.

The Conformal, calibration, fairness, and robustness outputs were generated in distinct experiment streams and dates. They must not be combined into a single-model claim until regenerated on the same frozen strict model and evaluation protocol.

## 7. Code and test status

A group-aware option has been added to repeated nested CV. With `--grouping-strategy exact_feature_vector`, exact identical predictor profiles are assigned to a single group and kept together in both outer evaluation folds and inner model-selection folds. This sensitivity analysis does not recover participant identity and cannot replace participant-, family-, clinic-, or temporal-level validation.

Targeted tests for this and adjacent modules: **46 passed**. Python compilation also passes. The complete project test suite is not certified in the current environment because the optional `cleanlab` dependency is absent. The six strict_v3 repeated nested-CV model jobs have not been run; the group-aware nested CV jobs have also not been run. Therefore no strict_v3 or grouped-CV performance result is claimed.

## 8. References

1. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*. 2024;385:e078378. doi:10.1136/bmj-2023-078378.
2. Moons KGM, Damen JAA, et al. PROBAST+AI: an updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence. *BMJ*. 2025;388:e082505. doi:10.1136/bmj-2024-082505.
3. Dalrymple M, Wild C. NHANES: data from the National Health and Nutrition Examination Survey. R package documentation, version 2.1.0. Accessed 29 Nov 2026.
4. National Center for Health Statistics. NHANES Survey Methods and Analytic Guidelines. Centers for Disease Control and Prevention; updated 2026.
5. American College of Cardiology/American Heart Association Joint Committee on Clinical Practice Guidelines. 2025 AHA/ACC guideline for prevention, detection, evaluation, and management of high blood pressure in adults. *Hypertension*. 2025;82:e212–e316. doi:10.1161/HYP.0000000000000249.
6. American Diabetes Association Professional Practice Committee. 2. Diagnosis and classification of diabetes: Standards of Care in Diabetes—2026. *Diabetes Care*. 2026;49(Suppl 1):S27–S49. doi:10.2337/dc26-S002.
7. Riley RD, Archer L, Snell KIE, et al. Evaluation of clinical prediction models (part 2): how to undertake an external validation study. *BMJ*. 2024;384:e074820. doi:10.1136/bmj-2023-074820.
8. Riley RD, Snell KIE, Archer L, et al. Evaluation of clinical prediction models (part 3): calculating the sample size required for an external validation study. *BMJ*. 2024;384:e074821. doi:10.1136/bmj-2023-074821.
9. Sounderajah V, Guni A, Liu X, et al. STARD-AI: reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nature Medicine*. 2025;31:3283–3289. doi:10.1038/s41591-025-03953-8.
10. Vasey B, Nagendran M, Campbell B, et al. DECIDE-AI: reporting guideline for the early-stage clinical evaluation of decision support systems driven by artificial intelligence. *Nature Medicine*. 2022;28:924–933. doi:10.1038/s41591-022-01772-9.
11. Nadeau C, Bengio Y. Inference for the generalization error. *Machine Learning*. 2003;52:239–281. doi:10.1023/A:1024068626366.
12. Holm S. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*. 1979;6(2):65–70.
13. Chen RJ, Wang JJ, Williamson DFK, et al. Algorithmic fairness in artificial intelligence for medicine and healthcare. *Nature Biomedical Engineering*. 2023;7:719–742. doi:10.1038/s41551-023-01056-8.
