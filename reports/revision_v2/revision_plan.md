# REVISION PLAN V2 (lập sau Phase 0, dựa trên đo đạc thực tế)

## Ước lượng tài nguyên (đo ngày 2026-11-19, 1 CPU, 3 GB RAM)
Thời gian fit 1 lượt cả 5 thuật toán trên 80% dữ liệu (giây): NHANES ≈ 1.5 | Cardio ≈ 13 | Diabetes ≈ 15 | Hypertension Kaggle ≈ 58 (RandomForest chiếm 44s).
Một lần Nested CV (outer 5 × inner 3, kèm fit mọi thuật toán trên outer-train) ≈ 10–15 × thời gian trên.

## Cấu hình đánh giá (khai báo trước khi chạy, không đổi sau khi thấy kết quả)
| Mode | Phạm vi | Repeats | Mục đích |
|---|---|---|---|
| QUICK | 4 dataset, outer 3 / inner 2, thuật toán rút gọn (LR, LightGBM), 2 repeats | 2 | Kiểm thử chức năng/CI test. **Không** đưa vào bảng chính thức |
| RESEARCH | Cardio, Diabetes, NHANES: đủ 5 thuật toán, outer 5 / inner 3 | 5 | Kết quả chính thức của đợt revision |
| RESEARCH (rút gọn) | Hypertension Kaggle: bỏ RandomForest (quá chậm), outer 5 / inner 3 | 3 | Chỉ là Data Quality Case Study; ghi rõ cấu hình rút gọn |
Cấu hình "full" theo prompt (nhiều repeat hơn, đủ RF trên Hypertension) **NOT COMPLETED** trừ khi ghi rõ khác trong REVISION_CHANGELOG.

## Cặp mô hình so sánh (định nghĩa trước, độc lập kết quả)
Hỏi: "mô hình phức tạp có thêm giá trị so với baseline đơn giản?" ⇒ 4 cặp/dataset: {RandomForest, XGBoost, LightGBM, CatBoost} so với LogisticRegression. Kiểm định: Nadeau–Bengio corrected resampled t-test trên chênh AUC theo từng (repeat, fold); hiệu chỉnh Holm trong từng dataset. Kết quả DeLong/McNemar OOF cũ giữ lại nhưng gắn nhãn EXPLORATORY.

## Thứ tự thực hiện
1. Phase 1 + 3 (code): `src/eval_metrics.py`, `src/stat_tests.py`, `src/repeated_nested_cv.py`, sửa mô tả `bootstrap_auc_ci`; unit test. Chạy QUICK, sau đó RESEARCH ở nền.
2. Phase 2: Split conformal (train/calibration/test tách, q_hat finite-sample, lưu model + q_hat), sửa Dashboard.
3. Phase 4/5: provenance (GAP table), label validity bổ sung, Controlled Label Noise experiment, Health Score sensitivity/ablation.
4. Phase 6–8: baseline comparison, calibration/fairness/robustness kiểm tra, rà soát tuyên bố quá mức.
5. Phase 9–11: Single Source of Truth (`reports/results/`, `src/reporting/`), đồng bộ báo cáo.
6. Phase 14: pytest đầy đủ, compileall, ZIP.

## Hạng mục có rủi ro không hoàn thành trong môi trường này
- PyTorch chưa cài ⇒ đánh giá AutoEncoder (Phase 8) có thể chỉ ở mức rà soát code/ghi GAP.
- Truy xuất metadata gốc Kaggle (URL, uploader, license) cần truy cập web/hồ sơ tải gốc ⇒ nếu không xác minh được thì ghi `UNVERIFIED SOURCE METADATA`, không suy đoán.
- Kiểm thử Dashboard bằng trình duyệt (DOM/JS) không khả thi; chỉ kiểm tra ở mức import/`streamlit.testing.AppTest` nếu chạy được.
