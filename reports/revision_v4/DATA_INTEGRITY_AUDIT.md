# Data Integrity Audit — Revision V3

> Báo cáo này phân biệt snapshot hiệu năng legacy_v2 với sensitivity audit strict_v3. Không có huấn luyện mô hình mới trong lần chạy audit này.

## 1. So sánh chính sách làm sạch

| Dataset | Legacy rows | Strict rows | Legacy duplicates | Strict duplicates | Positive rate legacy | Positive rate strict |
|---|---:|---:|---:|---:|---:|---:|
| hypertension | 174,982 | 174,982 | 0 | 0 | 0.7188 | 0.7188 |
| cardio | 68,699 | 68,699 | 0 | 0 | 0.4950 | 0.4950 |
| diabetes | 96,128 | 96,128 | 11 | 0 | 0.0882 | 0.0882 |
| hypertension_nhanes | 4,177 | 4,158 | 0 | 0 | 0.3553 | 0.3550 |

## 2. Diabetes: giữ nguyên tuổi nguồn, tránh tạo trùng do clipping

Raw có 911 hàng tuổi <1 năm. Sau legacy_v2, 96,128 hàng có 11 hàng trùng do tuổi bị clip về 1; strict_v3 giữ 910 hàng tuổi <1 và còn 0 hàng trùng hoàn toàn.
Không thể kết luận dữ liệu tuổi <1 là hợp lệ lâm sàng chỉ từ file; strict_v3 chọn không sửa giá trị nguồn và yêu cầu người nghiên cứu xác minh cohort/nhãn.

## 3. NHANES-derived: giá trị huyết áp không dương

Trong tập complete-case legacy có 19 hàng DBP không dương; strict_v3 loại các hàng SBP/DBP không dương trước khi tạo nhãn, còn 4,158 hàng.
Đây là endpoint do dự án suy ra từ phép đo một lần, không phải chẩn đoán lâm sàng. Kết quả hiệu năng legacy không được tự động gán cho strict_v3.

## 4. Cardio: lịch sử raw → cleaned chưa thể tái lập hoàn toàn

Raw có 70,000 dòng; tệp cleaned có 68,723 dòng; 1,277 ID không còn trong tệp cleaned. Trong các ID chung, 101 cặp SBP/DBP bị hoán đổi và 7 giá trị SBP âm được chuyển sang trị tuyệt đối.
Đối chiếu này mô tả thay đổi đo được, không khôi phục được lý do xử lý gốc. Cần script/notebook nguồn và quy tắc loại từng hàng.

## 5. Model validation: baseline và Group CV

Baseline được so sánh ghép cặp trên cùng (repeat, outer-fold); p-value Holm được hiệu chỉnh trong từng dataset. Nadeau–Bengio CI là xấp xỉ, không tương đương kiểm chứng trên cohort mới.

| Dataset/Track | Baseline | ΔAUC (nested − baseline) | 95% CI | p Holm |
|---|---|---:|---:|---:|
| cardio | Age+BMI LR | +0.1330 | [0.1283, 0.1377] | 1.94e-27 |
| cardio_screening | Age+BMI LR | +0.1222 | [0.1178, 0.1266] | 3.99e-27 |
| diabetes | Age+BMI LR | +0.1662 | [0.1619, 0.1706] | 1.51e-30 |
| diabetes_screening | Age+BMI LR | +0.0177 | [0.0161, 0.0194] | 1.77e-17 |
| hypertension | Age+BMI LR | -0.0020 | [-0.0082, 0.0042] | 1 |
| hypertension_nhanes | Age+BMI LR | +0.0267 | [0.0123, 0.0411] | 0.000791 |

### Group CV theo hash vector đặc trưng

| Dataset/Track | Overlap hàng test ở Stratified CV | Overlap ở Group CV | AUC Stratified | AUC Group | ΔAUC |
|---|---:|---:|---:|---:|---:|
| cardio/full | 335 | 0 | 0.8017 | 0.8015 | -0.0002 |
| cardio/screening | 471 | 0 | 0.7906 | 0.7907 | +0.0001 |
| diabetes/full | 40 | 0 | 0.9787 | 0.9786 | -0.0001 |
| diabetes/screening | 5669 | 0 | 0.8301 | 0.8300 | -0.0001 |

## 6. Trạng thái kết quả và điều không được suy diễn

- Các bảng hiệu năng, conformal, fairness và robustness hiện lưu trong `reports/results/` được huấn luyện dưới `legacy_v2`.
- `strict_v3` mới chỉ được dùng cho kiểm toán tác động của chính sách làm sạch; chưa chạy lại model selection, nested CV, calibration, conformal, fairness hoặc SHAP.
- Vì vậy bản thảo chỉ báo cáo hiệu năng legacy như snapshot lịch sử có provenance nội bộ; tuyệt đối không gọi nó là hiệu năng của strict_v3.
- Các thiếu hụt provenance Kaggle vẫn OPEN/PARTIAL; không được tự suy diễn uploader, license, cohort hay cách tạo nhãn.

## 7. Nguồn dữ liệu nội bộ

- `reports/results/model_metrics.json`
- `reports/results/conformal_results.json`
- `reports/experiments/group_cv/summary.json`
- `reports/experiments/repeated_nested_cv/research/*/summary.json`
- `data/raw/PROVENANCE_GAP_TABLE.md`
- `reports/THREATS_TO_VALIDITY.md`
