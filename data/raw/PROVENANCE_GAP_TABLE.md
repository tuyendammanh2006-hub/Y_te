# Bảng GAP về provenance (Phase 8.1)

Trạng thái: `OPEN` = chưa có bằng chứng; `PARTIAL` = có một phần; `MEASURED` = đo trực tiếp từ file.
Hành động gợi ý chỉ nêu việc cần làm từ hồ sơ tải gốc — không được điền bằng suy đoán.

| ID | Dataset | Trường thiếu | Trạng thái | Cần gì để đóng GAP |
|---|---|---|---|---|
| G01 | Cardio | Original URL / dataset title | PARTIAL (ứng viên từ bên thứ ba, chưa xác minh) | Lịch sử tải hoặc trang Kaggle đối chiếu tệp |
| G02 | Cardio | Uploader/owner, version, access date, license | OPEN | Trang dataset Kaggle + ngày tải |
| G03 | Cardio | Quy tắc raw→cleaned (1,277 hàng bị bỏ; 101 hoán đổi ap_hi/ap_lo; 7 đổi dấu) | MEASURED (kết quả), OPEN (quy tắc/ai thực hiện) | Script/notebook đã tạo `cardio_train_cleaned.csv` |
| G04 | Cardio | Định nghĩa lâm sàng của nhãn `cardio` | OPEN | Mô tả của chủ dataset |
| G05 | Diabetes | URL, title, uploader, version, access date, license | OPEN | Hồ sơ tải gốc |
| G06 | Diabetes | Quy tắc tạo nhãn; loại mẫu đo glucose (fasting/random) | OPEN | Mô tả của chủ dataset. Đo được: nhãn không khớp quy tắc HbA1c≥6.5 (agreement 0.81, κ=0.27) |
| G07 | Hypertension Kaggle | URL, title, uploader, version, access date, license | OPEN | Hồ sơ tải gốc |
| G08 | Hypertension Kaggle | Dữ liệu thực hay tổng hợp; quy tắc tạo nhãn | OPEN | Mô tả của chủ dataset. Đo được: κ=0.000 so với quy tắc ACC/AHA và ESC/JNC7 |
| G09 | NHANES | Access date, license, version package | OPEN | Ghi lại khi tải lại; kiểm tra URL còn hoạt động |
| G10 | NHANES | Thiếu trọng số khảo sát (dữ liệu đã resample) | MEASURED (hạn chế) | Dùng NHANES gốc với trọng số nếu muốn ước lượng dân số |
| G11 | NHANES | 37 hàng BPDiaAve=0 chưa xử lý | MEASURED | Quyết định loại/giữ có ghi lý do (không tự ý đổi kết quả cũ) |
| G12 | Tất cả | Inclusion criteria ở mức nghiên cứu gốc (quần thể, nơi thu thập) | OPEN | Tài liệu của chủ dataset |


## Revision V4 addendum (29 Nov 2026)

- NHANES `nhanes_raw.csv` is a 10,000-row educational resample distributed via the R package `NHANES`, not original CDC raw files. Package documentation explicitly says it is not a research database.
- 37 records have `BPDiaAve=0` in the full local 10,000-row file; only 19 survive the legacy adult/ID-deduplicated/complete-case modelling pipeline. These counts use different denominators and must not be conflated.
- Adult subset before ID de-duplication: 7,481 rows / 4,835 unique IDs; keep-first dedup removes 2,646 rows (35.37%). This changes the multiplicity structure and does not restore the original survey design.
- Exact repeated predictor-vector groups in strict_v3 must be treated as profile repetition, not person duplication. Diabetes Screening has 30.60% of rows in repeated profiles and 14.31% of rows in mixed-label profiles; no source person ID is available to conclude these are the same participants.


## V6 addendum (29 Nov 2026) — historical

- Initially in the offline V6 session, G09 and XPT/BPQ restoration were blocked (`wwwn.cdc.gov` unreachable).

## V6-final addendum (30 Nov / 03 Dec 2026)

- **G09 / NHANES CDC XPT & BPQ (CLOSED for `nhanes_cdc_2009_2012.csv`):** All 8 original CDC XPT files (`DEMO_F/G`, `BMX_F/G`, `BPX_F/G`, `BPQ_F/G`) are stored in `data/raw/nhanes_xpt/`, hashed in `data/raw/XPT_MANIFEST.json`, and reconciled 100% by `SEQN` (`reports/revision_v6_execution/XPT_RECONCILIATION.json`: `fully_consistent = true`, `0` mismatched columns). `BPQ020/030/040A/050A` were merged into `data/raw/nhanes_cdc_2009_2012_bpq.csv` and analyzed in `reports/revision_v6_execution/NHANES_BPQ_ENDPOINT_SENSITIVITY.csv`.
- **G01–G08 & G12 (Kaggle metadata & external study inclusion criteria):** Remain **OPEN** (`UNVERIFIED SOURCE METADATA`).
- **G10–G11:** Refer only to the legacy deprecated R-package `NHANES` teaching resample (`archive/nhanes_r_package_resample_legacy.csv`), superseded by `nhanes_cdc_2009_2012.csv`.
