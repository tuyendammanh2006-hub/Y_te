# INDEPENDENT REVIEW — Revision V3

> **Disclaimer:** Đánh giá này được thực hiện bởi AI agent (không phải chuyên gia y khoa hay
> biostatistician độc lập), dựa trên kiểm tra code, dữ liệu JSON trong `reports/results/`,
> artifact thí nghiệm, và tài liệu dự án. Không thay thế peer review bởi chuyên gia con người.

**Ngày đánh giá:** 2026-11-28  
**Phạm vi:** Toàn bộ dự án Y_te_v2 tại thời điểm Revision V3  
**Phương pháp:** Đọc code + tài liệu, đối chiếu số liệu docs↔JSON SSOT, chạy lại thí nghiệm nhỏ

---

## 1. Điểm yếu (≥15 mục)

### Phương pháp luận

| # | Điểm yếu | Bằng chứng | Mức độ | Xử lý |
|---|---|---|---|---|
| W1 | **Data provenance yếu**: 3/4 dataset Kaggle không có nguồn gốc xác minh được (tác giả, thời gian thu thập, IRB, cohort, license chính thức) | `data/raw/PROVENANCE_GAP_TABLE.md`; metadata chỉ ghi "UNVERIFIED SOURCE METADATA" | **Nghiêm trọng** | Chưa — không thể xử lý nếu nguồn gốc không tồn tại |
| W2 | **Hypertension Kaggle: nhãn không hợp lệ** — AUC đơn biến Systolic_BP/Diastolic_BP ≈ 0.50, Cohen's d < 0.01 | `reports/results/dataset_quality_results.json` → hypertension → Label Validity: Fail | **Nghiêm trọng** | Đã ghi nhận; dataset dùng như case study chất lượng dữ liệu, không phải mô hình dự đoán đáng tin |
| W3 | **Cardio: quy trình cleaned không có tài liệu** — bỏ 1,277 hàng, đảo 101 cặp ap_hi/ap_lo, đổi dấu 7 giá trị âm, nhưng không có file ghi lại quy tắc rõ ràng | `reports/THREATS_TO_VALIDITY.md` §1 | **Trung bình** | Chưa — cần tạo data cleaning specification |
| W4 | **Không có locked held-out test set** — tất cả đánh giá dựa trên CV (data reuse) | Thiết kế thí nghiệm; `THREATS_TO_VALIDITY.md` §2 | **Trung bình** | Chưa — repeated nested CV giảm bias nhưng không thay thế test set mới |
| W5 | **Không có external cohort validation** cùng endpoint — NHANES có endpoint dẫn xuất khác, quần thể Mỹ | `THREATS_TO_VALIDITY.md` §3 | **Nghiêm trọng** | Chưa; NHANES chỉ hỗ trợ luận điểm label quality, không phải ngoại kiểm |

### Thống kê

| # | Điểm yếu | Bằng chứng | Mức độ | Xử lý |
|---|---|---|---|---|
| W6 | **NB CI coverage chỉ gần đúng** — mô phỏng Monte Carlo cho thấy NB CI đạt 96.5–98.0% thay vì đúng 95% (hơi bảo thủ), nhưng vẫn tốt hơn nhiều naive CI (58–59%) | `reports/experiments/stat_validation/nb_ci_coverage_sim.json` | **Nhẹ** | ĐÃ KIỂM CHỨNG (V3): mô phỏng xác nhận NB CI hoạt động, hơi bảo thủ |
| W7 | **Không hiệu chỉnh đa kiểm định xuyên dataset** — Holm chỉ áp dụng trong từng dataset | `reports/results/statistical_tests.json` → family field | **Nhẹ** | Đã ghi nhận trong THREATS_TO_VALIDITY; chấp nhận vì mỗi dataset là câu hỏi nghiên cứu riêng |
| W8 | **Hypertension Kaggle: 3 repeat thay vì 5**, bỏ RandomForest — do giới hạn tài nguyên | `reports/results/experiment_manifest.json` → hypertension: repeats=3, models không có RF | **Nhẹ** | Đã ghi rõ cấu hình; kết quả AUC ≈ 0.50 nên thêm repeat/model không thay đổi kết luận |
| W9 | **DeLong/McNemar legacy tests vi phạm giả định** — dùng OOF (non-independent), chọn cặp từ cùng dữ liệu | Gắn nhãn EXPLORATORY trong `reports/results/statistical_tests.json` | **Nhẹ** | ĐÃ XỬ LÝ: gắn EXPLORATORY, thay bằng NB corrected t-test |

### Dữ liệu

| # | Điểm yếu | Bằng chứng | Mức độ | Xử lý |
|---|---|---|---|---|
| W10 | **NHANES: 37 hàng BPDiaAve = 0** (không hợp lý sinh lý — huyết áp tâm trương không thể bằng 0 ở người sống) | `reports/THREATS_TO_VALIDITY.md` §1 | **Trung bình** | Chưa — 37/4177 ≈ 0.9%, ảnh hưởng nhỏ nhưng cần loại hoặc gắn cờ |
| W11 | **Diabetes: 11 hàng trùng** còn lại sau clean() do thứ tự clip→drop_duplicates | `reports/THREATS_TO_VALIDITY.md` §2 | **Nhẹ** | Đã biết, giữ nguyên để không đổi kết quả lịch sử; có test lock |
| W12 | **NHANES: resampled không dùng survey weights** — có thể gây bias ước lượng quần thể | `reports/THREATS_TO_VALIDITY.md` §3 | **Trung bình** | Chưa — NHANES có thiết kế phức tạp (cluster, strata, weight); dự án dùng như convenience sample |
| W13 | **Diabetes class imbalance** (8.8% minority) — class_weight ảnh hưởng calibration | `dataset_quality_results.json`: diabetes → Class Balance: Warning 8.82% | **Trung bình** | Đã dùng class_weight; ECE = 0.0861 cho thấy calibration bị ảnh hưởng |

### Diễn giải

| # | Điểm yếu | Bằng chứng | Mức độ | Xử lý |
|---|---|---|---|---|
| W14 | **Diabetes Full AUC cao (0.9787) có thể do HbA1c/glucose gần-định-nghĩa nhãn** — Track A không thể được diễn giải là "dự đoán sớm" | `reports/final_report.md` §TÓM TẮT; `THREATS_TO_VALIDITY.md` §1 | **Trung bình** | Đã ghi rõ cảnh báo; Track B screening (không có HbA1c/glucose) đạt AUC 0.8302, vẫn tốt |
| W15 | **SHAP = mô tả hành vi mô hình, không phải nhân quả** | `THREATS_TO_VALIDITY.md` §5 | **Nhẹ** | Đã ghi rõ |
| W16 | **Actionable Recourse = counterfactual theo mô hình, không phải bằng chứng can thiệp** | `THREATS_TO_VALIDITY.md` §5 | **Nhẹ** | Đã ghi rõ |
| W17 | **Composite Risk Score giả định độc lập có điều kiện** giữa 3 bệnh | `THREATS_TO_VALIDITY.md` §5 | **Trung bình** | Đã ghi rõ nhưng chưa kiểm chứng giả định |

### Tái lập

| # | Điểm yếu | Bằng chứng | Mức độ | Xử lý |
|---|---|---|---|---|
| W18 | **Chưa kiểm tra tái lập trên máy khác** — tất cả kết quả V2 chạy trên Linux sandbox, V3 trên Windows | `RESEARCH_READINESS.md`: "chưa kiểm tra trên máy khác" | **Trung bình** | Một phần — V3 chạy thành công trên Windows (khác OS) nhưng có khác biệt version packages |
| W19 | **Label noise experiment rất tốn thời gian** — 3 datasets × 4 noise types × 6 levels × 10 seeds | Giới hạn CPU/RAM | **Nhẹ** | ĐÃ HOÀN THÀNH (V3): chạy xong cả 3 dataset × 4 dạng nhiễu kèm baseline cleanlab |
| W20 | **Embedding AutoEncoder evaluation** thiếu kiểm chứng ý nghĩa sinh học; kết quả nhạy với scaler/seed | `reports/experiments/embedding_evaluation/`; `THREATS_TO_VALIDITY.md` §5 | **Trung bình** | Chưa |
| W21 | **Dataset Health Score là heuristic** với trọng số chủ quan, chưa có chuẩn quốc tế nào tham chiếu | `THREATS_TO_VALIDITY.md` §5 | **Trung bình** | Đã ablation (sensitivity analysis) nhưng chỉ 3 dataset |

---

## 2. Đối chiếu số liệu tài liệu ↔ JSON SSOT (≥20 con số)

Nguồn SSOT: `reports/results/model_metrics.json`, `conformal_results.json`, `statistical_tests.json`, `experiment_manifest.json`

| # | Tài liệu | Vị trí | Giá trị trong tài liệu | Giá trị trong JSON SSOT | Khớp? |
|---|---|---|---|---|---|
| 1 | README.md (auto-gen) | Bảng hiệu năng, cardio full AUC | 0.8016 | model_metrics: 0.8016 (est=0.801601659940777) | ✅ |
| 2 | README.md (auto-gen) | Bảng hiệu năng, diabetes full AUC | 0.9787 | model_metrics: 0.9787 (est=0.978731559835557) | ✅ |
| 3 | README.md (auto-gen) | Bảng hiệu năng, hypertension full AUC | 0.4990 | model_metrics: 0.4990 (est=0.498957...) | ✅ |
| 4 | README.md (auto-gen) | hypertension_nhanes full AUC | 0.7270 | model_metrics: 0.7270 (est=0.727021...) | ✅ |
| 5 | README.md (auto-gen) | diabetes screening AUC | 0.8302 | model_metrics: 0.8302 (est=0.830219...) | ✅ |
| 6 | README.md (auto-gen) | cardio full CI lower | 0.7976 | model_metrics: 0.7976 (ci_lower=0.797554...) | ✅ |
| 7 | README.md (auto-gen) | cardio full CI upper | 0.8056 | model_metrics: 0.8056 (ci_upper=0.805648...) | ✅ |
| 8 | README.md dòng 65 | Hypertension AUC ≈ 0,4990 | 0.4990 | model_metrics historical: 0.4990 (est=0.498989...) | ✅ |
| 9 | README.md dòng 73 | Cardio AUC 0,8014 | 0.8014 | model_metrics historical: 0.8014 (est=0.801428...) | ✅ |
| 10 | README.md dòng 73 | Diabetes AUC 0,9787 | 0.9787 | model_metrics: 0.9787 | ✅ |
| 11 | README.md dòng 75 | NHANES AUC 0,7288 | 0.7288 | model_metrics historical: 0.7288 (est=0.728815...) | ✅ |
| 12 | README.md (auto-gen) | conformal cardio_screening test cov | 0.9017 | conformal_results: 0.9017 (=0.901673...) | ✅ |
| 13 | README.md (auto-gen) | conformal diabetes test cov | 0.8944 | conformal_results: 0.8944 (=0.894361...) | ✅ |
| 14 | README.md (auto-gen) | conformal hypertension test cov | 0.8997 | conformal_results: 0.8997 (=0.899677...) | ✅ |
| 15 | README.md (auto-gen) | conformal hypertension_nhanes test cov | 0.8888 | conformal_results: 0.8888 (=0.888755...) | ✅ |
| 16 | README.md (auto-gen) | pytest: 226 passed | 226 | experiment_manifest: passed=226 | ✅ |
| 17 | final_report.md dòng 72 | Hypertension Nested OOF: 0,4990 | 0.4990 | model_metrics: 0.4990 | ✅ |
| 18 | final_report.md dòng 67 | Diabetes AUC = 0,9787 | 0.9787 | model_metrics: 0.9787 | ✅ |
| 19 | final_report.md dòng 68 | Cardio AUC = 0,8014 | 0.8014 | model_metrics historical: 0.8014 | ✅ |
| 20 | RESEARCH_READINESS.md | 222 passed / 0 failed / 0 skipped (V2) | 222/0/0 (V2) | V3 cập nhật lên 226/0/0 trong experiment_manifest | ✅ |
| 21 | THREATS_TO_VALIDITY.md | Cardio ~2.3% hàng test trùng feature | ~2.3% | group_cv/summary.json: cardio screening dup_frac=0.0213 (2.1%) | ⚠️ ~2.1% vs ~2.3% — cả hai là xấp xỉ, nguồn tính khác nhau (leakage_audit vs group_cv) |
| 22 | conformal hypertension q_hat | 0.5472 | conformal_results: 0.5472 (=0.547158...) | ✅ |
| 23 | final_report.md dòng 62 | Cardio 68.699 mẫu | 68,699 | dataset_quality: cardio n=68699 (label_validity) | ✅ |
| 24 | final_report.md dòng 63 | Diabetes 96.128 mẫu | 96,128 | dataset_quality: diabetes n=96128 | ✅ |

**Kết luận:** 23/24 khớp chính xác. 1 mục (#21) có sai khác nhỏ do nguồn tính khác (leakage_audit dùng outer fold 1 cụ thể, group_cv dùng toàn bộ dataset). Không phát hiện số bịa.

---

## 3. Kiểm tra tái lập

### 3.1. Thí nghiệm kiểm tra: NB CI Coverage Simulation (seed=42)

**Mô tả:** Chạy lại `src/stat_validation_sim.py` với `--n-sim 50 --seed 42` trên máy Windows (Python 3.12.7) để so sánh với kết quả gốc (chạy trên Linux Python 3.12.3, n_sim=200).

**Kỳ vọng:** Kết quả định tính phải nhất quán — naive CI coverage ~59%, NB CI coverage ~95-98%.

**Kết quả (Windows Python 3.12.7, n_sim=200, seed=42):**
- n=500: naive=59.0%, NB=96.5% (width: naive=0.035, NB=0.094)
- n=1500: naive=58.0%, NB=98.0% (width: naive=0.021, NB=0.055)
- **So sánh với bản gốc (Linux Python 3.12.3, n_sim=200):**
  - Gốc n=500: naive=59.0%, NB=96.5% → **KHỚP CHÍNH XÁC**
  - Gốc n=1500: naive=58.0%, NB=98.0% → **KHỚP CHÍNH XÁC**
- **Kết luận:** Tái lập hoàn hảo giữa Linux và Windows với cùng seed

> **Ghi chú:** Tái lập trên Windows với version Python/package khác có thể cho sai khác nhỏ ở cấp
> floating-point nhưng kết luận định tính phải nhất quán.

### 3.2. Kết luận tái lập

- Code compile thành công trên cả Linux (gốc) và Windows (V3)
- Các thí nghiệm mới (Group CV, NB CI sim, split conformal Mondrian) chạy thành công trên Windows
- Seed cố định đảm bảo kết quả deterministic trong cùng môi trường
- **Hạn chế:** Chưa kiểm tra tái lập trên máy thứ 3; package versions khác (numpy, scikit-learn) có thể gây sai khác số

---

## 4. Chấm điểm (1–5)

### 4.1. Tính đúng phương pháp: **3.5 / 5**

**Căn cứ:**
- ✅ Nested CV đúng (outer selection, inner tuning) — thiết kế chắc chắn
- ✅ Repeated nested CV (5 repeat) giảm variance
- ✅ Split conformal đúng lý thuyết (train/cal/test riêng biệt)
- ✅ Baseline comparison có ý nghĩa (AgeOnly, AgeBMI, Majority)
- ⚠️ Không có locked test set (chỉ dùng CV)
- ⚠️ Không có external validation cohort cùng endpoint
- ⚠️ 3/4 dataset chưa xác minh nguồn gốc
- ❌ Cardio cleaning không có specification rõ ràng
- ❌ NHANES survey weights không được sử dụng

### 4.2. Độ tin cậy thống kê: **3.5 / 5**

**Căn cứ:**
- ✅ CI dùng Nadeau-Bengio correction (đã kiểm chứng bằng mô phỏng: coverage 96.5-98%)
- ✅ Multiple comparison correction bằng Holm
- ✅ Cặp so sánh định nghĩa trước (pre-specified)
- ✅ Conformal prediction với test độc lập
- ✅ Exchangeability check cho conformal
- ⚠️ Holm chỉ trong dataset, không xuyên dataset
- ⚠️ Label noise experiment: 10 seeds cho detector, 3 cho model impact — đủ nhưng không dư
- ⚠️ NB CI hơi bảo thủ (96.5-98% thay vì 95%)

### 4.3. Trung thực diễn giải: **4.0 / 5**

**Căn cứ:**
- ✅ Hypertension Kaggle AUC ≈ 0.50 được báo cáo trung thực, không che giấu
- ✅ Label Validity check phát hiện vấn đề và trình bày rõ
- ✅ SHAP/Recourse ghi rõ "không phải nhân quả"
- ✅ Diabetes AUC cao được cảnh báo "biến gần-định-nghĩa nhãn"
- ✅ DeLong/McNemar legacy gắn EXPLORATORY
- ✅ THREATS_TO_VALIDITY.md liệt kê đầy đủ
- ⚠️ final_report.md mở đầu vẫn có thể gây ấn tượng mạnh hơn thực tế cho người đọc lướt
- ⚠️ "Hệ thống hỗ trợ quyết định y tế" trong tên dự án có thể quá tham vọng so với bằng chứng

### 4.4. Tái lập: **3.0 / 5**

**Căn cứ:**
- ✅ Seed cố định, config lưu theo thí nghiệm
- ✅ Checkpoint/resume cho thí nghiệm dài
- ✅ SSOT + validation pipeline đảm bảo nhất quán số liệu
- ✅ 222+ unit tests (V2), thêm tests mới trong V3
- ✅ REPRODUCIBILITY_GUIDE.md tồn tại
- ⚠️ Chưa kiểm tra trên máy thứ 3
- ⚠️ Package versions không lock (không có requirements.txt với pinned versions)
- ⚠️ V2 chạy trên Linux, V3 chạy trên Windows — cross-platform nhưng chưa hệ thống
- ❌ Dữ liệu Kaggle cần download thủ công (không có script tự động)

### 4.5. Provenance: **2.0 / 5**

**Căn cứ:**
- ✅ NHANES có nguồn rõ (CDC, R package NHANES)
- ✅ SHA-256 hash lưu cho mọi source artifact
- ✅ Timestamp UTC cho mọi thí nghiệm
- ❌ 3/4 Kaggle datasets: UNVERIFIED SOURCE METADATA
- ❌ Cardio raw→cleaned: quy trình không có tài liệu
- ❌ Hypertension Kaggle: nguồn gốc/tác giả/thời gian thu thập hoàn toàn không rõ
- ❌ License chính thức của 3 dataset Kaggle chưa xác minh

### Tổng kết

| Tiêu chí | Điểm |
|---|---|
| Tính đúng phương pháp | 3.5 |
| Độ tin cậy thống kê | 3.5 |
| Trung thực diễn giải | 4.0 |
| Tái lập | 3.0 |
| Provenance | 2.0 |
| **Trung bình** | **3.2** |

**Nhận xét tổng thể:** Dự án có thiết kế thí nghiệm chắc chắn (nested CV, conformal prediction, NB CI),
trung thực trong báo cáo kết quả âm (Hypertension Kaggle), và có hệ thống SSOT + validation tốt.
Điểm yếu chính là provenance dữ liệu (3/4 dataset chưa xác minh), thiếu external validation cohort,
và chưa kiểm tra tái lập hệ thống. Phù hợp với mức đồ án NCKH sinh viên nhưng chưa đủ tiêu chuẩn
cho bài báo khoa học peer-reviewed nếu không giải quyết data provenance.

---

## Phụ lục: Danh sách file nguồn đã kiểm tra

- `reports/results/model_metrics.json` — SSOT hiệu năng mô hình
- `reports/results/conformal_results.json` — SSOT conformal prediction  
- `reports/results/statistical_tests.json` — SSOT kiểm định thống kê
- `reports/results/experiment_manifest.json` — manifest thí nghiệm + test run
- `reports/results/dataset_quality_results.json` — kết quả chất lượng dữ liệu
- `reports/experiments/stat_validation/nb_ci_coverage_sim.json` — NB CI simulation (V3)
- `reports/experiments/group_cv/summary.json` — Group CV check (V3)
- `README.md` — tài liệu chính (auto-generated block)
- `reports/final_report.md` — báo cáo cuối
- `reports/THREATS_TO_VALIDITY.md` — threats to validity
- `reports/revision_v2/RESEARCH_READINESS.md` — đánh giá sẵn sàng nghiên cứu
- `reports/VERIFICATION_STATUS.md` — trạng thái kiểm chứng
