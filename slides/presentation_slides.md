# BỘ SLIDE BẢO VỆ — BẢN ĐỒNG BỘ V6–V7

**Đề tài:** Kiểm toán độ tin cậy của học máy dự đoán nguy cơ bệnh trên dữ liệu y tế công khai  
**Sinh viên:** Đàm Mạnh Tuyên — DHKL18A3HN — UNETI  

> Trạng thái: Đồng bộ theo thực nghiệm V6 (`5×5×3×5`, `strict_v3`, hoàn tất 6/6 tác vụ) và V7 (`reports/revision_v7_deepdive/`), khớp với [NCKH_RESEARCH_STORY_VN.md](../NCKH_RESEARCH_STORY_VN.md) và [AIESI_2027_Bai_bao_Y_te.docx](../AIESI_2027_Bai_bao_Y_te.docx).

## Slide 1 — Tiêu đề
- Độ tin cậy của học máy dự đoán nguy cơ bệnh trên dữ liệu y tế công khai
- Đàm Mạnh Tuyên — DHKL18A3HN — UNETI
- 4 nguồn dữ liệu (6 cấu hình): NHANES CDC 2009–2012 • Cardio • Diabetes • Hypertension Kaggle
- Trọng tâm: Nhãn • Rò rỉ đặc trưng • Giá trị tăng thêm so với Tuổi + BMI • Hiệu chuẩn & Net Benefit

## Slide 2 — Câu hỏi nghiên cứu và thang bằng chứng
- **Câu hỏi trung tâm:** Với dữ liệu y tế công khai, mô hình học máy có đáng tin không và hơn mô hình đơn giản (`Tuổi + BMI`) bao nhiêu?
- **4 bước kiểm chứng theo thứ tự:**
  1. Nhãn có hợp lệ không? (đối chiếu huyết áp đo, AUC từng đặc trưng, hoán vị nhãn)
  2. Đặc trưng có làm lộ nhãn không? (ablation giữ/bỏ HbA1c, glucose, huyết áp)
  3. Học máy hơn baseline bao nhiêu? (Nested CV lặp `5×5×3×5`, 5 mô hình, hiệu chỉnh Holm)
  4. Xác suất có đáng tin, có ích và công bằng? (ECE/CITL, Decision Curve, kiểm định theo chu kỳ NHANES, nhóm)

## Slide 3 — Dữ liệu, nguồn gốc và loại nhãn
| Nguồn dữ liệu | N (`strict_v3`) | Tỷ lệ dương | Track | Loại nhãn & trạng thái nguồn |
|---|---:|---:|---|---|
| **NHANES CDC 2009–2012** | 11.335 | 37,1% (34,1% có trọng số) | Full (7 biến không BP) / Screening | Huyết áp đo một lần (proxy); đối chiếu 6 XPT gốc (`DEMO/BMX/BPX`) & nối 2 `BPQ` |
| **Cardio** (`cardio_train_cleaned.csv`) | 68.699 | 49,5% | Full / Screening (bỏ chol, gluc) | Nhãn nguồn Kaggle; nguồn gốc chưa xác minh |
| **Diabetes** (`diabetes_prediction_dataset.csv`) | 96.128 | 8,8% | Full / Screening (bỏ HbA1c, glucose) | Nhãn nguồn Kaggle (proxy chẩn đoán); nguồn gốc chưa xác minh |
| **Hypertension Kaggle** (`hypertension_dataset.csv`) | 174.982 | 71,9% | Full | Nhãn nguồn Kaggle; kiểm tra hợp lệ nhãn không đạt |

## Slide 4 — Phát hiện 1: Nhãn Hypertension Kaggle không chứa tín hiệu
- Tỷ lệ nhãn dương khi huyết áp đo ≥ 140/90 là **71,8%**, khi < 140/90 là **72,0%**.
- AUC đơn biến cao nhất trong cả 22 đặc trưng chỉ **0,503** (Cholesterol); riêng huyết áp tâm thu/tâm trương chỉ **0,498 / 0,501**.
- Hoán vị nhãn 20 lần (CV 3-fold LogReg): trung bình **0,499** (max **0,502**), so với CV 5-fold quan sát **0,494**.
- Benchmark Nested CV `5×5×3×5`: **0,499 (KTC 95%: 0,495–0,503)** — không vượt Majority (`p_holm = 0,556`) hay Tuổi + BMI (`p_holm = 0,556`).
- Kết luận thận trọng: nhãn độc lập với đặc trưng đo được (không suy diễn nguồn gốc sinh dữ liệu).

## Slide 5 — Phát hiện 2: AUC cao thường đến từ biến định nghĩa bệnh
- **Diabetes:** AUC `0,979` khi có HbA1c + glucose → giảm còn **`0,830`** khi bỏ cả hai (`LightGBM` chỉ dùng 2 xét nghiệm đã đạt `0,942`). Track Full **không phải** sàng lọc sớm.
- **NHANES CDC:** đưa huyết áp đo (`BPXSY_mean`, `BPXDI_mean`) vào đặc trưng nâng AUC từ **`0,738`** lên **`0,970`** (tái dựng chính quy tắc định nghĩa nhãn).
- **Cardio:** bỏ huyết áp (`ap_hi`, `ap_lo`) làm AUC giảm từ `0,801` xuống `0,701`; chỉ giữ huyết áp đã đạt `0,754`.
- Kết quả dùng cho sàng lọc là các mô hình **không** chứa biến định nghĩa bệnh.

## Slide 6 — Thiết kế đánh giá chống rò rỉ và đa kiểm định
- Tiền xử lý (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) khớp riêng bên trong từng tập train của fold.
- **Repeated Nested Stratified CV:** `5 repeats × 5 outer × 3 inner` (`25` ước lượng outer fold), 5 thuật toán (`LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`, `CatBoost`).
- 3 baseline (`Majority`, `Age-only LR`, `Age+BMI LR`) đánh giá ghép cặp trên **cùng** outer folds.
- KTC 95% và p-value dùng kiểm định t hiệu chỉnh **Nadeau–Bengio** (`df = 24`); hiệu chỉnh đa kiểm định **Holm** cho 24 phép so sánh mô hình vs LR và 18 phép so sánh mô hình được chọn vs baseline.

## Slide 7 — Phát hiện 3: Bảng benchmark 6/6 và ΔAUC so với Tuổi + BMI
| Tác vụ (`strict_v3`, `5×5×3×5`) | N | AUC Nested (KTC 95%) | Chọn nhiều nhất (/25) | ΔAUC vs Tuổi+BMI | p Holm |
|---|---:|---:|---|---:|---:|
| **NHANES CDC (Full)** | 11.335 | **0,738** (0,728–0,747) | LR (20) | **+0,017** | < 0,001 |
| **Diabetes Screening** | 96.128 | **0,830** (0,825–0,835) | LR (21) | **+0,018** | < 0,001 |
| **Cardio Screening** | 68.699 | **0,791** (0,786–0,795) | CatBoost (25) | **+0,122** | < 0,001 |
| **Cardio Full** | 68.699 | **0,802** (0,798–0,806) | CatBoost (25) | **+0,133** | < 0,001 |
| **Diabetes Full†** | 96.128 | **0,979** (0,977–0,980) | CatBoost (25) | **+0,166** | < 0,001 |
| **Hypertension Kaggle** | 174.982 | **0,499** (0,495–0,503) | LightGBM (10) | **−0,002** | 0,556 |

- Trong các bài toán sàng lọc thực sự (NHANES, Diabetes Screening), học máy chỉ hơn Tuổi + BMI **+0,017 đến +0,018 AUC**; giữa 5 thuật toán chênh nhau < 0,01 AUC (trên NHANES, LightGBM `p_holm = 0,002` và XGBoost `p_holm = 0,015` còn thấp hơn LR).

## Slide 8 — Phát hiện 4: Xác suất thô, hiệu chuẩn lại và Decision Curve
- Vì LR/RF/LightGBM/CatBoost huấn luyện với trọng số lớp cân bằng (XGBoost dùng mặc định), xác suất thô bị đẩy cao hơn thực tế khi tỷ lệ dương lệch khỏi 50%:
  - **Diabetes Screening** (tỷ lệ dương 8,8%): ECE thô **`0,273`** (CITL `−2,35`) → hiệu chuẩn lại cross-fit giảm còn **`0,006`** (Brier `0,175 → 0,069`).
  - **NHANES CDC** (tỷ lệ dương 37,1%): ECE thô **`0,103`** (CITL `−0,52`) → còn **`0,040`**.
  - **Cardio** (tỷ lệ dương 49,5%): ECE thô vốn tốt (`0,006`).
- **Decision Curve:** ở Diabetes Screening, xác suất thô cho net benefit **âm từ ngưỡng ~0,12** (`−0,015` tại 0,14), trong khi bản hiệu chuẩn lại dương (`+0,031`, nhỉnh hơn Tuổi+BMI `+0,027`). Ở NHANES tại ngưỡng 0,20: bản hiệu chuẩn lại đạt `0,247` so với `0,214` (xét nghiệm tất cả) và `0,239` (Tuổi+BMI).

## Slide 9 — Đối chiếu XPT gốc CDC, độ nhạy BPQ và kiểm định theo chu kỳ
- **Xử lý 8 tệp XPT CDC 2009–2012:** 6 tệp `DEMO/BMX/BPX` đối chiếu khớp **100%** theo `SEQN` (0 cột lệch giá trị); nối 2 tệp `BPQ020/030/040A/050A` (`n = 11.317`).
- **Độ nhạy định nghĩa nhãn (trọng số `WTMEC4YR`):** đo tăng một lần khám `34,1%` vs tự khai `30,3%`, đang dùng thuốc `22,9%`, đo/thuốc `44,5%`, đo/tự khai `47,7%` (bảng chéo: `1.942` đo cao chưa từng chẩn đoán, `1.618` tự khai nhưng đo bình thường).
- **Kiểm định theo chu kỳ NHANES** (phát triển 1 chu kỳ → kiểm chu kỳ còn lại, 2 chiều × 2 track): AUC ngoài **`0,733–0,739`**, hơn Tuổi+BMI `+0,012` đến `+0,017`; LR được chọn 4/4 lần; hiệu chuẩn lại giảm ECE `0,105–0,118 → 0,035–0,056`.

## Slide 10 — Công bằng theo nhóm và Explainable AI (SHAP)
- **Công bằng mô tả trên chu kỳ ngoài NHANES** (ngưỡng cố định 0,5 và Youden):
  - Giới tính: chênh lệch TPR nhỏ (`0,01–0,07`), FPR `0,12–0,21`.
  - Chủng tộc (`RIDRETH1`): chênh lệch TPR `0,13–0,27`, FPR `0,22–0,28`.
  - Nhóm tuổi: chênh lệch rất lớn (TPR `0,70–0,88`, FPR `0,92–0,95`) do điểm số phụ thuộc mạnh vào tuổi và tỷ lệ bệnh tăng theo tuổi — chưa áp dụng giảm thiểu.
- **SHAP:** minh họa đóng góp của đặc trưng trong mô hình (global & local), **không chứng minh quan hệ nhân quả y khoa**.

## Slide 11 — Split Conformal Prediction (bất định mức từng ca)
- Tách độc lập `60/20/20` (train / calibration / locked-test); chọn mô hình chỉ trong train; tính $\hat{q}$ chỉ trên calibration.
- Phân tách rõ 3 loại tập dự đoán: singleton (`{0}`/`{1}`), uncertain (`{0,1}`), và empty (`{}` — giữ nguyên là bất thường, không gán thành âm tính).
- Bảo đảm độ phủ biên 90% chỉ đúng dưới giả định exchangeability nội bộ nguồn dữ liệu; không tự động đảm bảo theo từng phân nhóm hay trên quần thể bệnh viện khác.

## Slide 12 — Track A, Actionable Recourse & Bảng nguy cơ tổng hợp (Phụ lục kỹ thuật)
- **Track A (không xét nghiệm máu):** minh họa đánh đổi khi loại bỏ xét nghiệm (`Cardio 0,802 → 0,791`; `Diabetes 0,979 → 0,830`).
- **Actionable Recourse:** tìm thay đổi counterfactual trên đòn bẩy lối sống (giữ `height/weight → BMI` nhất quán) — không phải phác đồ điều trị.
- **Composite Risk Panel & AutoEncoder Embedding:** chạy độc lập các mô hình trên cùng một hồ sơ demo; giả định độc lập có điều kiện chỉ mang tính minh họa.

## Slide 13 — Kiến trúc hệ thống & Ứng dụng Dashboard
- **Pipeline:** `Data/XPT Audit → Strict/Legacy Cleaning → Nested CV & Baselines → Calibration & DCA → Conformal & Fairness → Dashboard / Patient PDF`.
- **Dashboard Streamlit:** dự đoán cá nhân, SHAP local/global, What-if, Split Conformal, Track A sàng lọc, Patient Report PDF kèm cảnh báo rõ *"nguyên mẫu nghiên cứu, không phải chẩn đoán y khoa"*.

## Slide 14 — Kiểm thử tự động và khả năng tái lập
- Kiểm thử phần mềm trên Python `3.12.7` (`compileall` đạt; `pytest -q -rs` đạt **`258 passed, 7 skipped`**, kiểm tra pipeline dữ liệu, đối chiếu XPT/BPQ, `strict_v3`, Nested CV, Split Conformal, kiểm định thống kê, SSOT và tải các trang Dashboard).
- Toàn bộ hash dữ liệu thô, `XPT_MANIFEST.json`, `XPT_RECONCILIATION.json`, chỉ số tách fold và cấu hình chạy được lưu vết để tái lập.

## Slide 15 — Hạn chế đã biết và hướng phát triển
- **Hạn chế trung thực:**
  - Chưa có cohort ngoại kiểm độc lập khác nguồn (hai chu kỳ NHANES thuộc cùng chương trình NCHS).
  - Nguồn gốc 3 bộ Kaggle chưa xác minh; nhãn NHANES là huyết áp đo một lần (proxy), nhãn Diabetes là proxy chẩn đoán.
  - Kiểm định Nadeau–Bengio và hiệu chuẩn lại cross-fit là xấp xỉ; mô hình huấn luyện chưa đưa trọng số khảo sát vào hàm mất mát.
  - Kết quả phục vụ nghiên cứu, **không dùng chẩn đoán hay quyết định điều trị**.
- **Hướng tiếp theo:** kiểm định trên cohort độc lập khác nguồn, huấn luyện với nhãn kết hợp đo + khai báo/thuốc (`BPQ`), và đánh giá các phương pháp giảm thiểu chênh lệch theo nhóm tuổi/chủng tộc.
