# Model Card — Tăng huyết áp (hypertension)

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


**Thuật toán:** LightGBM  
**Phiên bản:** v2 (Nested Stratified 5-Fold CV, Outer OOF)  
**Phương pháp đánh giá:** Nested Stratified 5-Fold CV (outer=5, inner=3) for model selection; final model refit on 100% cleaned training data

## Hiệu năng (đánh giá bằng Nested Stratified 5-Fold CV, Outer Out-Of-Fold — CHÍNH THỨC)
- ROC-AUC: **0.4990** (0.4990 (95% CI: 0.4960–0.5020))
- Brier Score: 0.2478
- F1-Score: 0.6666 | Precision: 0.7190 | Recall: 0.6213
- MCC: 0.0006 | Average Precision: 0.7183

## Dữ liệu huấn luyện
- Cỡ mẫu: 174982 | Tỉ lệ dương tính: 0.7188
- Dataset Health Score: 65.0/100 (❌ Fail)
- Đặc trưng số: Age, BMI, Cholesterol, Systolic_BP, Diastolic_BP, Alcohol_Intake, Stress_Level, Salt_Intake, Sleep_Duration, Heart_Rate, LDL, HDL, Triglycerides, Glucose
- Đặc trưng hạng mục: Country, Smoking_Status, Physical_Activity_Level, Family_History, Diabetes, Gender, Education_Level, Employment_Status

## Công bằng (Fairness)
- Equal Opportunity Diff (giới tính): 0.0408
- Demographic Parity Diff (giới tính): 0.0430
- Có phương án Fairness Mitigation: Có

## Độ ổn định (Robustness)
- AUC giảm tối đa khi nhiễu 30%: 0.2511

## Mục đích sử dụng
**Nên dùng cho:** KHÔNG khuyến nghị sử dụng — xem cảnh báo dưới.

**KHÔNG dùng cho:** KHÔNG dùng để tự chẩn đoán, tự điều trị, hoặc thay thế tư vấn/xét nghiệm y khoa. KHÔNG dùng cho dân số/độ tuổi ngoài phạm vi dữ liệu huấn luyện.

## Lưu ý quan trọng
⚠️ Model Diagnostics và 5 phương pháp độc lập khác (tương quan, Mutual Information, SHAP, Label Validity Check, Robustness Analysis) đều xác nhận bộ dữ liệu Kaggle này không mang tín hiệu dự đoán thật (AUC≈0,4990, ngang ngẫu nhiên). Model Card này được sinh ra đầy đủ như mọi bệnh khác để MINH BẠCH hoá phát hiện này, không phải để khuyến khích sử dụng mô hình.

## Cân nhắc đạo đức
Recommendation Engine là rule-based, không phải hệ chẩn đoán được kiểm chứng lâm sàng. Xem Fairness Analysis để biết chênh lệch hiệu năng giữa các nhóm nhân khẩu học trước khi triển khai cho một quần thể cụ thể.