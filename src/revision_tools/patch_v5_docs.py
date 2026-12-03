from pathlib import Path
import re
ROOT=Path(__file__).resolve().parents[2]

p=ROOT/'data/raw/DATA_PROVENANCE.md'
s=p.read_text(encoding='utf-8')
s=s.replace('NHANES-derived results provide external-cohort evidence. Population,\n  period, endpoint definition, resampling, and complete-case selection differ\n  from the Kaggle cohorts, so the result does not prove clinical validity.',
'''NHANES-derived results are an exploratory cross-sectional experiment on an educational resample distributed by the R package `NHANES`; they are NOT an external validation cohort and MUST NOT be used for population inference. The package documentation explicitly says its 10,000-row resampled dataset is adapted for teaching and is not suitable as a research database. Use the original CDC/NCHS cycle files and survey design variables for research.''')
s=s.replace('| NHANES-derived hypertension | `nhanes_raw.csv` | CDC NHANES values distributed through the R package `NHANES`; details are in `NHANES_SOURCE.md` | Derived from measured average systolic/diastolic BP using ACC/AHA 2017 threshold | External cohort evidence, not prospective clinical validation |',
'''| NHANES-derived elevated BP | `nhanes_raw.csv` | Educational resample from R package `NHANES`; not original CDC analytic files | Project-derived label from one survey-visit combined BP measure: SBP≥130 or DBP≥80 | Exploratory teaching-resample experiment only; not external validation and not survey-representative |''')
s=s.replace('### NHANES — lưu ý dữ liệu (đo trực tiếp)\n- 37 hàng (0.89%) có `BPDiaAve = 0` (không hợp lý sinh lý); pipeline hiện **không** loại; nhãn của các hàng này chỉ do SBP quyết định.\n- Dữ liệu qua resample của package `NHANES`, không có trọng số khảo sát ⇒ không đại diện chính thức cho dân số Mỹ.',
'''### NHANES — lưu ý dữ liệu (đo trực tiếp)
- `nhanes_raw.csv` có 10.000 hàng, 6.779 ID duy nhất; 2.133 ID groups lặp và 3.221 hàng dư so với một hàng/ID. Trong 7.481 dòng tuổi ≥18, chỉ có 4.835 ID duy nhất; thao tác giữ bản ghi đầu theo ID bỏ 2.646 dòng (35,37%). Đây là bản resample phục vụ giảng dạy; dedup không thể khôi phục thiết kế khảo sát gốc.
- 37 hàng toàn bộ file có `BPDiaAve = 0`; 19 hàng xuất hiện trong tập complete-case legacy_v2 sau lọc tuổi/ID/đặc trưng. strict_v3 loại SBP/DBP không dương trước khi suy nhãn. Không được nhầm hai mẫu số này.
- Package `NHANES` nêu rõ dữ liệu đã điều chỉnh để giáo dục và không phù hợp làm database nghiên cứu. Phải thay bằng dữ liệu gốc CDC/NCHS nếu mục tiêu là ngoại kiểm hoặc suy luận dân số.''')
p.write_text(s,encoding='utf-8')

p=ROOT/'data/raw/NHANES_SOURCE.md'
p.write_text('''# Nguồn gốc và giới hạn của `nhanes_raw.csv`

## Kết luận provenance

`nhanes_raw.csv` **không phải tệp dữ liệu NHANES nguyên bản tải trực tiếp từ CDC/NCHS**. Đây là bản sao bảng `NHANES` 10.000 hàng được phân phối qua R package `NHANES`, chứa các biến đo lường lấy từ các chu kỳ khảo sát 2009–2010 và 2011–2012 nhưng đã được xử lý/resample để phục vụ giảng dạy.

Tài liệu package mô tả `NHANESraw` có 20.293 quan sát cùng bốn biến trọng số; `NHANES` có 10.000 hàng được resample từ `NHANESraw` nhằm điều chỉnh tình trạng oversampling. Cùng tài liệu cảnh báo dữ liệu package đã được điều chỉnh cho mục đích giáo dục và **không phù hợp để dùng làm research database**; nghiên cứu phải tải các tệp gốc từ NHANES và làm theo hướng dẫn phân tích chính thức.

Nguồn tài liệu: R Documentation, `NHANES: NHANES 2009-2012 with adjusted weighting`, https://search.r-project.org/CRAN/refmans/NHANES/html/NHANES.html (truy cập 29/11/2026).

## Kiểm toán ID tại bản local

- Local file: 10.000 × 76.
- ID duy nhất: 6.779.
- Nhóm ID lặp: 2.133.
- Số dòng dư so với một dòng/ID: 3.221.
- Trong nhóm Age ≥18: 7.481 dòng nhưng 4.835 ID duy nhất. Việc giữ dòng đầu cho mỗi ID loại 2.646 dòng (35,37%).

Không được diễn giải các số này thành số người tham gia độc lập hoặc số liệu survey-weighted. Không thể đảo ngược resampling/dedup để tái tạo xác suất chọn mẫu hay phương sai thiết kế khảo sát.

## Vai trò được phép trong nghiên cứu hiện tại

Tạm thời chỉ sử dụng như một **thí nghiệm khám phá trên bộ dữ liệu giảng dạy đã resample** để kiểm tra khả năng chạy pipeline với nhãn huyết áp do dự án tự dẫn xuất. Không gọi là:

- dữ liệu CDC raw;
- cohort ngoại kiểm độc lập;
- mẫu đại diện dân số Hoa Kỳ;
- bằng chứng xác nhận chẩn đoán tăng huyết áp.

## Cần làm nếu tiếp tục hướng NHANES

1. Tải các tệp CDC/NCHS gốc theo đúng chu kỳ cần nghiên cứu (ví dụ DEMO, BPX, BMX và các bảng xét nghiệm cần thiết).
2. Ghép bảng theo `SEQN`; lưu lại version, ngày tải, hash, codebook, eligibility/skip patterns và lý do loại mẫu.
3. Giữ biến trọng số phù hợp với module đo lường (ví dụ MEC exam weights), cùng `SDMVSTRA` và `SDMVPSU`; khi gộp chu kỳ phải áp dụng hướng dẫn chu kỳ cụ thể của NCHS.
4. Phân tích bằng công cụ survey-aware và báo cáo weighted estimates, design-based SE/CI; kiểm tra cỡ mẫu hiệu dụng và độ tin cậy thống kê của từng subgroup.
5. Xác định endpoint là `survey_measured_elevated_bp` chứ không phải chẩn đoán đã xác nhận. Huyết áp tại một buổi khảo sát không tự động thay thế quy trình xác nhận chẩn đoán.

## Trích dẫn

Pruim R, Horton NJ, Kaplan D. *NHANES: Data from the US National Health and Nutrition Examination Study*. R package documentation. CRAN. https://cran.r-project.org/package=NHANES.

Centers for Disease Control and Prevention, National Center for Health Statistics. *Guidelines for High Quality Analyses of NHANES Data*. First published 26 January 2026. https://wwwn.cdc.gov/nchs/nhanes/QualityAnalysesGuidelines.aspx.
''',encoding='utf-8')

# update config labels: names are descriptive metadata only; no algorithm depends on them
p=ROOT/'src/config.py'; s=p.read_text(encoding='utf-8')
s=s.replace('"endpoint_type": "synthetic_diagnostic_label",','"endpoint_type": "unverified_source_label",')
s=s.replace('"endpoint_type": "survey_diagnostic_label",','"endpoint_type": "unverified_source_label",')
s=s.replace('"endpoint_type": "derived_clinical_label",','"endpoint_type": "survey_measured_elevated_bp_project_derived",')
p.write_text(s,encoding='utf-8')

# Update README erratum and expanded warnings
p=ROOT/'README.md'; s=p.read_text(encoding='utf-8')
s=s.replace('For Diabetes, it does not clip source ages below 1 to 1 and removes exact duplicates after transformation. For NHANES-derived data, it removes records with non-positive systolic or diastolic blood pressure before deriving the project endpoint.',
'''For Diabetes, it does not clip source ages below 1 to 1. The 11 exact duplicates were produced by the legacy age-clipping transformation; strict_v3 avoids creating those artificial duplicates (it does not reduce the 96,128-row count). For NHANES-derived data, it removes records with non-positive systolic or diastolic blood pressure before deriving the project endpoint.''')
s=s.replace('| Diabetes | 96,128 | 96,128 | 11 exact duplicates removed; 910 retained rows still have source age below 1 and require provenance clarification |',
'''| Diabetes | 96,128 | 96,128 | Legacy age clipping created 11 post-transform duplicate rows; strict_v3 preserves source age and avoids creating them. 910 rows with source age <1 remain and need source/cohort clarification |''')
s=s.replace('| NHANES-derived | 4,177 | 4,158 | 19 rows with non-positive BP removed before endpoint derivation |',
'''| NHANES teaching-resample | 4,177 | 4,158 | 19 complete-case records with non-positive BP removed before project endpoint derivation; this is not a CDC original/research-ready cohort |''')
s=s.replace('The counts above refer to the legacy pipeline and current model artifacts. Source details that are not present in `data/raw/DATA_PROVENANCE.md` remain unverified; do not infer the original uploader, URL, license, or label rule from a dataset filename.',
'''The counts above refer to the legacy pipeline and current model artifacts. The file `nhanes_raw.csv` is an educational package resample, explicitly not suitable as a research database per its R package documentation. Project-level ID de-duplication removes 2,646 of 7,481 adult rows (35.37%) in this file and does not recover the original NHANES design. Source details for the three Kaggle datasets remain unverified; do not infer uploader, URL, license, cohort or label rule from a filename.''')
s=s.replace('The existing Group CV groups exact duplicate feature vectors. This detects exact feature-vector overlap, but **it is not patient-level grouping** and does not establish that all related-person, near-duplicate, temporal, or household leakage has been eliminated.',
'''The existing Group CV is a one-model diagnostic for exact/rounded feature-vector overlap; it is not part of the nested inner model-selection loop, and it is not patient-level grouping. The additional strict_v3 profile audit finds substantial repeated predictor profiles, particularly in Diabetes Screening, including profiles with conflicting labels. Neither repeated profiles nor conflicting labels establish duplicate people; do not drop them without source IDs. A group-aware nested-CV sensitivity analysis is required before concluding exact-profile overlap does not materially alter model selection or performance.''')
s=s.replace('## 9. Essential scientific limitations','''## 9. Deep audit findings (Revision V4)

`reports/revision_v5/DEEP_RESEARCH_AUDIT_V4.md` and `deep_research_audit_v4.json` were generated from the local raw files and result artifacts. Key findings:

- Exact repeated feature profiles in strict_v3 account for 30.60% of Diabetes Screening rows; 14.31% of rows belong to repeated profiles that contain both outcome labels. These are profile-level statistics, not person-duplicate rates.
- In the NHANES package resample, 2,133 IDs repeat; after restricting to adults, keep-first-ID de-duplication removes 2,646/7,481 rows (35.37%). The input is not the original CDC data or a research-ready cohort.
- The six repeated nested CV jobs were run in two different Python/scientific package environments; Cardio Screening used Windows/Python 3.12.7 while the other five used Linux/Python 3.12.3.
- Calibration/fairness/robustness, conformal and repeated-Nested-CV artifacts were produced at different dates and via different split schemes; they must not be described as one locked common evaluation.
- Strict-v3 metrics and group-aware nested CV have not yet been run.

Run the reproducible audit:

```bash
python src/revision_tools/deep_research_audit_v4.py
```

## 10. Essential scientific limitations''')
p.write_text(s,encoding='utf-8')

# Provenance gap: clarify NHANES source and 37 vs 19 count
p=ROOT/'data/raw/PROVENANCE_GAP_TABLE.md'
if p.exists():
    s=p.read_text(encoding='utf-8')
    s += '''\n\n## Revision V4 addendum (29 Nov 2026)\n\n- NHANES `nhanes_raw.csv` is a 10,000-row educational resample distributed via the R package `NHANES`, not original CDC raw files. Package documentation explicitly says it is not a research database.\n- 37 records have `BPDiaAve=0` in the full local 10,000-row file; only 19 survive the legacy adult/ID-deduplicated/complete-case modelling pipeline. These counts use different denominators and must not be conflated.\n- Adult subset before ID de-duplication: 7,481 rows / 4,835 unique IDs; keep-first dedup removes 2,646 rows (35.37%). This changes the multiplicity structure and does not restore the original survey design.\n- Exact repeated predictor-vector groups in strict_v3 must be treated as profile repetition, not person duplication. Diabetes Screening has 30.60% of rows in repeated profiles and 14.31% of rows in mixed-label profiles; no source person ID is available to conclude these are the same participants.\n'''
    p.write_text(s,encoding='utf-8')

# Add revision changelog
out=ROOT/'reports/revision_v5/REVISION_CHANGELOG_V4.md'
out.write_text('''# Revision V4 — Deep research integrity review\n\nDate: 29 November 2026\n\n## Changes implemented\n- Corrected NHANES provenance: educational R-package resample, not original CDC file and not research-ready/external validation.\n- Reconciled NHANES non-positive DBP counts: 37 in the full local file vs 19 in the legacy eligible modelling subset.\n- Added reproducible exact feature-profile audit, including groups whose repeated predictor vector maps to conflicting labels.\n- Added analysis of NHANES ID multiplicity and Diabetes age strata.\n- Corrected endpoint metadata tags for datasets whose source label construction is unverified.\n- Added a distinct analysis-stream timestamp audit to prevent mixing metrics from different split strategies/artifacts.\n- Updated README and provenance records with exact scope boundaries.\n\n## Not implemented / not claimed\n- No retraining of the six strict_v3 nested-CV configurations.\n- No group-aware nested CV run; current group-CV artifact remains a single-model diagnostic.\n- No recovery of patient IDs or complete Kaggle provenance.\n- No original CDC NHANES analysis with weights, strata, PSU, or design-based uncertainty.\n- No independent clinical cohort or prospective clinical utility study.\n\n## Scientific correction\nEarlier shorthand used “25.5% duplicated rows” for Diabetes Screening. This referred to excess rows beyond the first copy per repeated feature profile, not all rows that belong to repeated profiles. The reproducible strict_v3 audit distinguishes: 30.60% of rows belong to repeated profiles; 25.32% are excess rows beyond one row/profile; 14.31% belong to repeated profiles with mixed labels. None of these percentages is a duplicate-person estimate.\n''',encoding='utf-8')
print('Patched project documentation and metadata')
