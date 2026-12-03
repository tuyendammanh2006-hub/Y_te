# Deep Research Integrity Audit — V4

> Tạo lúc UTC: 2026-11-29T06:47:12.285220+00:00
> Đây là kiểm toán mô tả dữ liệu và artifact; không huấn luyện mô hình và không xác nhận ngoại kiểm.

## 1. Trùng vector đặc trưng và nhãn trái ngược (strict_v3)

Trùng vector không chứng minh cùng một người. Nhóm có nhãn trái ngược là profile không xác định duy nhất nhãn trong schema hiện có; không được xóa hàng chỉ để tăng AUC.

| Bộ dữ liệu/track | N | % hàng thuộc profile lặp | Số nhóm lặp | Nhóm có nhãn trái ngược | % hàng trong nhóm nhãn trái ngược | Kích thước nhóm lớn nhất |
|---|---:|---:|---:|---:|---:|---:|
| cardio/full | 68,699 | 2.74% | 858 | 374 | 1.25% | 6 |
| cardio/screening | 68,699 | 3.90% | 1,220 | 550 | 1.86% | 6 |
| diabetes/full | 96,128 | 0.19% | 91 | 91 | 0.19% | 2 |
| diabetes/screening | 96,128 | 30.60% | 5,079 | 864 | 14.31% | 176 |
| hypertension/full | 174,982 | 0.00% | 0 | 0 | 0.00% | 1 |
| hypertension_nhanes/full | 4,158 | 0.00% | 0 | 0 | 0.00% | 1 |

## 2. NHANES package resampling và ID

Tệp có 10,000 hàng, 6,779 ID duy nhất; 2,133 nhóm ID lặp và 3,221 bản sao vượt quá một hàng/ID. Trong nhóm tuổi ≥18: 7,481 hàng, 4,835 ID; giữ một ID làm mất 2,646 hàng (35.37%). Dữ liệu là bản resample giảng dạy, không phải tệp CDC nguyên bản; không thể khôi phục trọng số/thiết kế khảo sát bằng thao tác dedup.

## 3. Diabetes: phân tầng tuổi mô tả

| Nhóm | N | Ca dương | Tỷ lệ dương | Tuổi TB |
|---|---:|---:|---:|---:|
| age<1 | 911 | 0 | 0.00% | 0.53 |
| age<18 | 17,219 | 82 | 0.48% | 8.37 |
| age>=18 | 82,781 | 8,418 | 10.17% | 48.86 |
| age>=65 | 18,568 | 3,798 | 20.45% | 73.87 |

Đây chỉ là mô tả file nguồn. Cần xác minh ý nghĩa tuổi, quy tắc nhãn và quần thể đích; không tự loại hoặc ép tuổi nếu không có protocol.

## 4. Cardio: raw-to-cleaned lineage

Raw 70,000×13, cleaned 68,723×13; 1,277 ID raw không còn trong cleaned. Trong ID ghép được, phát hiện 101 cặp huyết áp bị đảo và 7 SBP âm chuyển sang trị tuyệt đối. Chưa có script provenance đủ để xác minh lý do; nên tái tạo cleaned file từ raw với quy tắc công khai.

## 5. Tách biệt các luồng artifact

Các bảng nested CV, calibration, fairness, robustness và conformal không cùng thời điểm/cùng chiến lược chia mẫu. Không gộp chúng như thể chúng phát sinh từ cùng một mô hình khóa. Cần tái tạo downstream metrics trên outer-OOF hoặc locked test cùng một strict artifact version.

| Luồng | Số tệp | Timestamp UTC trong artifact |
|---|---:|---|
| calibration_extended | 4 | 2026-11-20T11:57:24Z, 2026-11-20T11:57:25Z |
| fairness_extended | 4 | 2026-11-20T11:56:07Z, 2026-11-20T11:56:09Z, 2026-11-20T11:56:10Z, 2026-11-20T11:56:11Z |
| robustness_extended | 4 | 2026-11-20T11:56:48Z, 2026-11-20T11:56:49Z, 2026-11-20T11:56:50Z |
| split_conformal | 6 | 2026-11-28T15:00:20Z, 2026-11-28T15:05:45Z, 2026-11-28T15:11:23Z, 2026-11-28T15:21:42Z, 2026-11-28T15:23:02Z, 2026-11-28T15:27:51Z |
| repeated_nested_cv | 6 | không ghi |

## 6. Khác biệt môi trường Nested CV

Có 2 môi trường Python/scientific stack khác nhau trong sáu cấu hình repeated nested CV. Cardio Screening là cấu hình chạy Windows/Python 3.12.7; các cấu hình còn lại chạy Linux/Python 3.12.3 với phiên bản NumPy, pandas, sklearn, SciPy và XGBoost khác. Không nên tuyên bố hoàn toàn tái lập cho một giao thức chạy đa cấu hình trước khi hợp nhất môi trường và chạy lại.

## 7. Các kết quả hiện tại vẫn là legacy_v2

| Dataset/track | AUC | 95% CI | ΔAUC vs Age+BMI LR | 95% CI Δ | p Holm |
|---|---:|---:|---:|---:|---:|
| cardio | 0.8016 | [0.7976, 0.8056] | +0.1330 | [+0.1283, +0.1377] | 1.94e-27 |
| cardio_screening | 0.7908 | [0.7863, 0.7953] | +0.1222 | [+0.1178, +0.1266] | 3.99e-27 |
| diabetes | 0.9787 | [0.9774, 0.9800] | +0.1662 | [+0.1619, +0.1706] | 1.51e-30 |
| diabetes_screening | 0.8302 | [0.8251, 0.8353] | +0.0177 | [+0.0161, +0.0194] | 1.77e-17 |
| hypertension | 0.4990 | [0.4944, 0.5035] | -0.0020 | [-0.0082, +0.0042] | 1 |
| hypertension_nhanes | 0.7270 | [0.7118, 0.7423] | +0.0267 | [+0.0123, +0.0411] | 0.000791 |

## 8. Điều chưa được thực hiện

- Chưa chạy group-aware nested CV trong đó cả inner model selection và outer evaluation đều giữ nguyên nhóm exact feature profile.
- Chưa có participant/family/household/clinic ID đã xác minh để thực hiện patient-level group split.
- Chưa huấn luyện lại sáu cấu hình theo strict_v3; toàn bộ model metrics trong bảng trên dùng legacy_v2.
- Chưa sử dụng NHANES original CDC cycle files với survey weights/strata/PSU; không có independent clinical cohort cùng endpoint.
- Chưa xác minh provenance/label-generation/license cho ba nguồn Kaggle.
- Chưa đánh giá prospective clinical utility với bác sĩ/người bệnh.

## 9. Hướng xử lý bắt buộc trước khi nộp

1. Đóng băng câu hỏi dự báo, thời điểm dự báo, endpoint, quần thể đích và danh sách biến có thể có ở thời điểm đó.
2. Tái tạo Cardio cleaned từ raw bằng script công khai; xác minh Diabetes age/endpoint; xác minh nguồn/nhãn Hypertension Kaggle hoặc giữ như negative case study.
3. Thay NHANES package teaching resample bằng original CDC files; ghép DEMO/BPX/BMX/lab theo SEQN; dùng đúng weights, SDMVSTRA, SDMVPSU và phương pháp survey-aware. Nếu không làm được, bỏ NHANES khỏi claims ngoại kiểm/dân số.
4. Chạy repeated nested CV với StratifiedGroupKFold ở cả inner và outer như sensitivity analysis cho repeated feature profiles; nếu có patient ID, ưu tiên group theo person/household/clinic. Không xóa profile lặp có label khác nhau.
5. Tập trung đánh giá calibration-in-the-large, slope, calibration curves + CI, Brier và decision curve trên test chưa dùng để chọn mô hình; không tối ưu threshold ở test.
6. Rerun fairness với subgroup N/event N/prevalence, calibration and utility, bootstrap resampling phù hợp; không sử dụng parity như tiêu chí công bằng duy nhất.
7. Rerun conformal trên đúng strict model/score, báo marginal coverage và set size; kiểm tra subgroup coverage chỉ khi cỡ mẫu đủ; không suy ra conditional guarantees.
8. Khóa môi trường (lock file/container), source hashes, seeds, git commit, split IDs, model-selection procedure; full test suite trong một môi trường.
9. Xin thẩm định độc lập hai người theo PROBAST+AI; hoàn thành TRIPOD+AI checklist. Nếu nghiên cứu vẫn là retrospective dataset methods study, không tự nhận là diagnostic accuracy clinical study theo STARD-AI.

## 10. Nguồn artifact nội bộ

Các giá trị được dựng trực tiếp từ `data/raw/*.csv`, `src/data_pipeline.py`, `reports/results/experiment_manifest.json`, `reports/experiments/repeated_nested_cv/research/*/summary.json` và các thư mục artifact liên quan. JSON kèm theo ghi đầy đủ con số máy đọc được.