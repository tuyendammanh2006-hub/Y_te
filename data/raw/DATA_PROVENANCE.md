# Data Provenance and Endpoint Audit (REVISED V2)

Phiên bản này bổ sung bảng provenance theo từng dataset, bảng GAP, và kết quả đo trực tiếp từ file.
Mọi trường **không có bằng chứng** được ghi `UNVERIFIED SOURCE METADATA`; không suy đoán từ tên file.
Dữ liệu máy đọc được: `provenance_registry.json` (sinh bởi `src/revision_tools/build_provenance.py`).
Bảng GAP riêng: `PROVENANCE_GAP_TABLE.md`.

## Provenance từng dataset (trường đo được vs chưa xác minh)

| Trường | Cardio | Diabetes | Hypertension (Kaggle) | Hypertension NHANES |
|---|---|---|---|---|
| Dataset title | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | NHANES (R package `NHANES`, bản sao GTPB/PSLS20) |
| Original URL | UNVERIFIED SOURCE METADATA (xem ứng viên bên dưới) | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | `https://raw.githubusercontent.com/GTPB/PSLS20/master/data/NHANES.csv` (ghi trong NHANES_SOURCE.md; chưa kiểm tra lại) |
| Uploader / tổ chức | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | CDC/NCHS (gốc); Pruim, Horton, Kaplan (package); GTPB (bản sao) |
| Version / snapshot | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | Chu kỳ 2009-2010, 2011-2012; phiên bản package UNVERIFIED |
| Access date | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA |
| License | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA | UNVERIFIED SOURCE METADATA |
| File phân tích | `cardio_train_cleaned.csv` | `diabetes_prediction_dataset.csv` | `hypertension_dataset.csv` | `nhanes_raw.csv` |
| Số hàng × cột (file phân tích) | 68,723 × 13 | 100,000 × 9 | 174,982 × 23 | 10,000 × 76 |
| Số hàng × cột (bản gốc nếu có) | 70,000 × 13 (`cardio_train.csv`, delimiter `;`) | — | — | — |
| SHA256 file phân tích | `ff446f47…378ce` | `f233fc47…9929b` | `51b64d8b…1084` | `83a8de3f…295` |
| SHA256 bản gốc | `21a705d2…0ffa10c` | — | — | — |
| Định nghĩa nhãn | cột `cardio` (0/1); định nghĩa lâm sàng không được ghi | cột `diabetes` (0/1); quy tắc tạo nhãn không được ghi | cột `Hypertension` (High/Low); quy tắc tạo nhãn không được ghi | Dự án tự dẫn xuất: SBP≥130 hoặc DBP≥80 (ACC/AHA 2017) |
| Tiêu chí đưa vào | UNVERIFIED | UNVERIFIED | UNVERIFIED | Age≥18; có BP; complete-case trên đặc trưng mô hình |
| Tiêu chí loại | Không ghi cho bước raw→cleaned (xem lineage); trong code: ap/height/weight sinh lý, ap_hi≥ap_lo | Trong code: gender='Other' | Trong code: không loại hàng | ID trùng, thiếu BP, thiếu đặc trưng |
| Cỡ mẫu sau `clean()` | 68,699 | 96,128 | 174,982 | 4,177 |

SHA256 đầy đủ nằm trong `provenance_registry.json` và `reports/reproducibility_manifest.json`.

### Cardio — ứng viên nguồn (CHƯA xác minh)
Một tài liệu bên thứ ba (RPubs) trích dẫn `https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset` cho tệp
`cardio_train.csv` (70,000 bản ghi, 13 thuộc tính, delimiter `;`), khớp cấu trúc với tệp gốc cục bộ. Đây **chỉ là ứng viên**:
chưa đối chiếu được với trang Kaggle, version, license, tên chủ sở hữu hay hash. Không dùng làm provenance đã xác minh.
Chưa thực hiện tìm kiếm tương tự cho 2 dataset Kaggle còn lại (kết quả: không có ứng viên).

### Cardio — lineage `cardio_train.csv` → `cardio_train_cleaned.csv` (đo trực tiếp bằng đối chiếu `id`)
- Bản cleaned **bỏ 1,277 hàng** so với bản gốc; quy tắc lọc **không được ghi** trong repo (các bound quan sát được: ap_hi 70–240, ap_lo 40–182, height 120–207, weight ≥30; thử tái tạo bằng bound đó **không** khớp đúng tập id).
- Bản cleaned **sửa giá trị**, không chỉ lọc: **101 hàng** có ap_hi/ap_lo bị hoán đổi lại (khi bản gốc ap_hi<ap_lo) và **7 giá trị huyết áp âm** bị đổi dấu.
- Hệ quả: các biến định nghĩa nhãn (ap_hi, ap_lo) trong file phân tích đã qua can thiệp không được tài liệu hoá. Cần ghi nhận trong Threats to Validity.

### NHANES — lưu ý dữ liệu (đo trực tiếp)
- `nhanes_raw.csv` có 10.000 hàng, 6.779 ID duy nhất; 2.133 ID groups lặp và 3.221 hàng dư so với một hàng/ID. Trong 7.481 dòng tuổi ≥18, chỉ có 4.835 ID duy nhất; thao tác giữ bản ghi đầu theo ID bỏ 2.646 dòng (35,37%). Đây là bản resample phục vụ giảng dạy; dedup không thể khôi phục thiết kế khảo sát gốc.
- 37 hàng toàn bộ file có `BPDiaAve = 0`; 19 hàng xuất hiện trong tập complete-case legacy_v2 sau lọc tuổi/ID/đặc trưng. strict_v3 loại SBP/DBP không dương trước khi suy nhãn. Không được nhầm hai mẫu số này.
- Package `NHANES` nêu rõ dữ liệu đã điều chỉnh để giáo dục và không phù hợp làm database nghiên cứu. Phải thay bằng dữ liệu gốc CDC/NCHS nếu mục tiêu là ngoại kiểm hoặc suy luận dân số.

---

# Nội dung provenance gốc (giữ nguyên từ phiên bản trước)

# Data Provenance and Endpoint Audit

This file records what is known about each source dataset and what must be
verified before treating the results as clinical evidence.

## Source inventory

| Dataset | Local file | Source currently recorded | Endpoint construction | Main audit status |
|---|---|---|---|---|
| Hypertension | `hypertension_dataset.csv` | Public Kaggle dataset; the original URL, version, access date, license, and uploader are not recorded in this repository | Uses the source `Hypertension` field (`High`/other) | **Not suitable for clinical prediction**: core BP variables fail the label-validity check and the model is treated as a data-quality case study |
| Cardio | `cardio_train_cleaned.csv` | Public Kaggle dataset; exact provenance metadata is not recorded in this repository | Uses the source `cardio` field | Research benchmark only; duplicate feature combinations and retrospective sampling limit external validity |
| Diabetes | `diabetes_prediction_dataset.csv` | Public Kaggle dataset; exact provenance metadata is not recorded in this repository | Uses the source `diabetes` field | `HbA1c_level` and `blood_glucose_level` are near label-defining measurements; full-model AUC is not evidence of early-risk prediction |
| NHANES-derived elevated BP | `nhanes_raw.csv` | Educational resample from R package `NHANES`; not original CDC analytic files | Project-derived label from one survey-visit combined BP measure: SBP≥130 or DBP≥80 | Exploratory teaching-resample experiment only; not external validation and not survey-representative |

## Required provenance fields for a final research release

For every Kaggle source, record the canonical URL, dataset title, uploader,
version or snapshot identifier, access date, license, file hash, row/column
counts before cleaning, label-generation description, and inclusion/exclusion
rules. Do not infer these fields from the local CSV after the fact.

The currently observed local file fingerprints and dimensions are recorded in
`reports/reproducibility_manifest.json` and checked by
`tests/test_reproducibility_manifest.py`. These fingerprints establish exactly
which local files were evaluated; they do not replace the missing original
Kaggle download metadata.

## Endpoint policy

- A high ROC-AUC is not automatically evidence of early disease-risk prediction.
- Results using variables that define or closely proxy the label must be called
  endpoint reconstruction or diagnostic-proxy performance.
- Track A is a retrospective screening experiment. It is not a validated
  clinical decision rule and must not replace diagnosis or laboratory testing.
- NHANES-derived results are an exploratory cross-sectional experiment on an educational resample distributed by the R package `NHANES`; they are NOT an external validation cohort and MUST NOT be used for population inference. The package documentation explicitly says its 10,000-row resampled dataset is adapted for teaching and is not suitable as a research database. Use the original CDC/NCHS cycle files and survey design variables for research.
- SHAP, recourse, and recommendations describe model associations or model
  behavior; they do not establish that changing a feature causes the outcome to
  change.
