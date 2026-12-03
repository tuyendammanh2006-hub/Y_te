# Defense Readiness: Claim, Evidence, Limitation

<!-- BEGIN AUTO-GENERATED:revision_v2 (không sửa tay; sinh bởi src/reporting/report_generator.py) -->
> **REVISION V2 — số liệu hiện hành.** Khối này được sinh tự động từ `reports/results/` (2026-11-28T16:21:40Z).
> Các con số/diễn giải nằm bên dưới khối này là **HISTORICAL** (phiên bản trước revision V2) và có thể đã bị thay thế.
> Đây là research prototype, không phải hệ thống chẩn đoán y khoa. Chi tiết: `reports/STATISTICAL_VALIDATION.md`, `reports/revision_v2/`.

**Hiệu năng hiện hành (Repeated Nested CV, RESEARCH):**

| Dataset | Track | ROC-AUC [CI 95% hiệu chỉnh] | Avg Precision | Brier | Log Loss | F1 | Sens | Spec | ECE | Cal. slope | Repeats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cardio | full | 0.8016 [0.7976, 0.8056] | 0.7829 | 0.1804 | 0.5408 | 0.7224 | 0.6972 | 0.7716 | 0.0094 | 0.9880 | 5/5 |
| cardio | screening | 0.7908 [0.7863, 0.7953] | 0.7735 | 0.1855 | 0.5528 | 0.7134 | 0.6890 | 0.7624 | 0.0097 | 0.9833 | 5/5 |
| diabetes | full | 0.9787 [0.9774, 0.9800] | 0.8867 | 0.0560 | 0.1647 | 0.6381 | 0.9131 | 0.9082 | 0.0861 | 0.9861 | 5/5 |
| diabetes | screening | 0.8302 [0.8251, 0.8353] | 0.3149 | 0.1753 | 0.5146 | 0.3366 | 0.7913 | 0.7183 | 0.2732 | 0.9447 | 5/5 |
| hypertension | full | 0.4990 [0.4944, 0.5035] | 0.7185 | 0.2394 | 0.6715 | 0.6708 | 0.6483 | 0.3502 | 0.1755 | -0.0549 | 3/3 |
| hypertension_nhanes | full | 0.7270 [0.7118, 0.7423] | 0.5491 | 0.2120 | 0.6121 | 0.5924 | 0.6844 | 0.6552 | 0.1209 | 0.9414 | 5/5 |

**Split Conformal (test độc lập):**

| Tag | Thuật toán | Target | q_hat | Calibration cov. | Independent-test cov. [CP 95%] | n_test | Mean set size | Singleton | Uncertain {0,1} | Empty {} | Cov. lớp dương | Cov. lớp âm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cardio_screening | CatBoost | 0.90 | 0.7094 | 0.9001 | 0.9031 [0.8980, 0.9080] | 13,740 | 1.455 | 0.545 | 0.455 | 0.000 | 0.896 | 0.910 |
| cardio | CatBoost | 0.90 | 0.7251 | 0.9001 | 0.9064 [0.9014, 0.9112] | 13,740 | 1.442 | 0.558 | 0.442 | 0.000 | 0.907 | 0.906 |
| diabetes_screening | LogisticRegression | 0.90 | 0.7156 | 0.9001 | 0.8992 [0.8949, 0.9034] | 19,226 | 1.402 | 0.598 | 0.402 | 0.000 | 0.927 | 0.896 |
| diabetes | CatBoost | 0.90 | 0.4458 | 0.9001 | 0.8933 [0.8888, 0.8976] | 19,226 | 0.966 | 0.966 | 0.000 | 0.034 | 0.875 | 0.895 |
| hypertension_nhanes | LogisticRegression | 0.90 | 0.6937 | 0.9019 | 0.8888 [0.8655, 0.9093] | 836 | 1.547 | 0.453 | 0.547 | 0.000 | 0.926 | 0.868 |
| hypertension | LightGBM | 0.90 | 0.5472 | 0.9000 | 0.8997 [0.8965, 0.9028] | 34,997 | 1.742 | 0.258 | 0.742 | 0.000 | 0.935 | 0.810 |

**Kiểm thử:**

- pytest: **226 passed**, 0 failed, 0 skipped, thời gian 217.97s
- Môi trường: Python 3.12.7; Windows-11-10.0.26200-SP0
- compileall: OK
- Thời điểm: 2026-11-28T16:21:38Z
<!-- END AUTO-GENERATED:revision_v2 -->


Use this file to keep the oral defense aligned with the evidence actually
stored in the repository. The safe answer is the strongest claim that the
evidence supports, not the strongest possible marketing sentence.

## Claim-evidence matrix

| Claim to present | Evidence to show | Boundary to state explicitly |
|---|---|---|
| The pipeline detects a low-quality hypertension cohort | Nested outer OOF AUC `0.4990`; BP label-validity Cohen's d `<0.01`; univariate AUC about `0.50`; `reports/data_quality_report.json` and `reports/model_diagnostics.json` | This is a data-quality case study, not a usable hypertension predictor |
| Cardio has useful retrospective discrimination | Nested outer OOF ROC-AUC `0.8014`; AP `0.7830`; model diagnostics gap about `0.015` | No prospective or clinical-impact validation |
| Diabetes Full Model reconstructs a diagnostic endpoint well | Nested outer OOF ROC-AUC `0.9787`; HbA1c and blood glucose are input features | Do not call this early-risk prediction; the measurements are close to label-defining |
| Diabetes Track A has screening signal without defining laboratory variables | Track A ROC-AUC `0.8299` versus Full Model `0.9787` | It is retrospective evidence and cannot replace laboratory testing |
| NHANES provides external-cohort evidence | ROC-AUC `0.7288`; label-validity Cohen's d `2.05`; BP excluded from model inputs | Population, period, endpoint construction, resampling, and complete-case selection differ; this is not final clinical validation |
| Nested CV protects the main estimate from preprocessing leakage | `src/cv_utils.py`, nested outer/inner fold design, automated test suite (xem khối AUTO-GENERATED phía trên; bản V1 trước revision: 128 passed) | The deployed artifact is refit on all cleaned data after model selection; its performance is not a new independent test estimate |
| Explainability supports auditability | SHAP global/local output and interaction analysis | SHAP is associational and does not prove causality |
| Recourse produces actionable model changes | `src/recourse.py` and dashboard outputs | Counterfactual changes are model recommendations, not evidence that changing the feature causes a clinical outcome |
| The code is reproducible locally | `reports/reproducibility_manifest.json`, `tests/test_reproducibility_manifest.py`, automated test suite (xem khối AUTO-GENERATED phía trên) | Original Kaggle URL/version/uploader/license still need confirmation from download records |

## Difficult questions and disciplined answers

### Why is Diabetes AUC so high?

Because HbA1c and blood glucose are included as predictors and are close to the
clinical definition of the label. The full model therefore measures endpoint
reconstruction. For screening without those variables, use the Track A result
and state that it still requires external validation.

### Does NHANES prove the method works clinically?

No. It shows that the same pipeline obtains meaningful discrimination in a
different cohort and that the hypertension label has stronger validity there.
It supports, but does not prove, the hypothesis that the Kaggle hypertension
cohort is defective.

### Why not remove the Kaggle hypertension dataset?

Keeping it is scientifically useful because the quality gate detects that its
label is inconsistent with the defining clinical measurements. It must not be
presented as a clinical prediction result.

### Why use nested CV?

The inner folds select a model without seeing the outer test fold. The outer
predictions estimate the model-selection procedure rather than a lucky result
from selecting the best model after inspecting all scores.

### Is the system a diagnostic tool?

No. It is a research and screening-support demonstrator. It does not replace
clinician assessment, laboratory tests, prospective validation, or regulatory
review.

### What remains before claiming 9.5+?

Confirm the original Kaggle download metadata, add a genuinely independent
external validation protocol for each endpoint, and produce a final result
presentation that uses the bounded claims above. These cannot be fabricated
from the local CSV files.
