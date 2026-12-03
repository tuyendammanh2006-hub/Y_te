**ĐỀ TÀI:**
### ADAPTIVE EXPLAINABLE PERSONALIZED HEALTHCARE DECISION SUPPORT SYSTEM USING HYBRID MACHINE LEARNING AND DEEP REPRESENTATION LEARNING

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

### (Hệ thống hỗ trợ quyết định y tế cá nhân hóa có khả năng thích nghi, giải thích, học biểu diễn bệnh nhân)

* **Hình thức:** Đề tài Nghiên cứu khoa học sinh viên (cá nhân)
* **Sinh viên thực hiện:** Tuyên
* **Lớp:** DHKL18A3HN
* **Đơn vị đào tạo:** Trường Đại học Kinh tế - Kỹ thuật Công nghiệp (UNETI) — Khoa Công nghệ Thông tin

Tài liệu chuẩn bị bảo vệ và kiểm toán claim nằm tại
[`DEFENSE_READINESS.md`](DEFENSE_READINESS.md), nối từng kết luận chính với
bằng chứng và giới hạn diễn giải tương ứng.

---

## TÓM TẮT ĐỀ TÀI (ABSTRACT)

Phần lớn đồ án/đề tài dự đoán bệnh mãn tính bằng học máy dừng lại ở việc so
sánh Accuracy giữa vài thuật toán trên một bộ dữ liệu đơn lẻ, không giải
thích được dự đoán, không đưa ra hành động theo sau, và không thể mở rộng
sang bệnh mới mà không viết lại phần lớn code. Đề tài này xây dựng một kiến
trúc khác: một **pipeline dùng chung, điều khiển bằng cấu hình** (config-
driven), kết hợp **Machine Learning** (so sánh 5 thuật toán: Logistic
Regression, Random Forest, XGBoost, LightGBM, CatBoost) với **Deep Learning**
(AutoEncoder học biểu diễn bệnh nhân phục vụ tìm kiếm tương tự), được kiểm
chứng thực nghiệm đồng thời trên **3 bài toán dữ liệu y tế công khai**: Tăng huyết áp
(174.982 bệnh nhân), Bệnh tim mạch (68.699 bệnh nhân sau làm sạch), và Đái
tháo đường (96.128 bệnh nhân sau làm sạch), lấy từ Kaggle.

Kết quả thực nghiệm (đánh giá bằng Nested Stratified 5-Fold Cross-Validation
— outer=5, inner=3, cho cả việc CHỌN thuật toán lẫn ƯỚC LƯỢNG hiệu năng —
trên 100% dữ liệu, xem mục 3.1) cho thấy mô hình CatBoost đạt ROC-AUC =
0,9787 cho Đái tháo đường và 0,8014 cho Bệnh tim mạch. Riêng kết quả Đái tháo
đường dùng HbA1c và glucose máu — các biến gần như định nghĩa nhãn — nên được
diễn giải là khả năng tái hiện endpoint chẩn đoán, không phải bằng chứng độc
lập về dự đoán nguy cơ sớm. Đáng chú ý, mô hình cho bộ Tăng huyết áp (Kaggle) chỉ đạt ROC-AUC
≈ 0,50 ở toàn bộ 5 thuật toán (chính thức theo Nested Outer OOF: 0,4990) — ngang bằng một mô hình đoán ngẫu nhiên.
Thay vì dừng lại ở kết luận "mô hình kém", đề tài bổ sung một bước **Label
Validity Check** (mục 2.4) và phát hiện: ngay cả huyết áp tâm thu/tâm trương
— chính là hai biến định nghĩa ra chẩn đoán tăng huyết áp về mặt lâm sàng —
cũng không khác biệt giữa hai nhóm nhãn (Cohen's d < 0,01). Để kiểm chứng
trực tiếp, đề tài bổ sung **External Cohort Evaluation** bằng dữ liệu NHANES-derived
(CDC): cùng kiến trúc, cùng pipeline, Label Validity Check chuyển từ Fail
sang Pass (Cohen's d = 2,05) và ROC-AUC tăng từ 0,4990 lên **0,7288** —
bằng chứng từ cohort bên ngoài ủng hộ giả thuyết bộ dữ liệu Kaggle cụ thể có
vấn đề về tính hợp lệ của nhãn; kết luận này chưa loại trừ khác biệt về quần
thể, endpoint hoặc quy trình complete-case. Mô hình chẩn đoán quá khớp (overfitting)
ở đúng bộ dữ liệu Kaggle này (Gap AUC in-sample − Out-Of-Fold = +0,28, xem
mục 4.9) càng củng cố kết luận trên: đây là dấu hiệu kinh điển của việc mô
hình "học vẹt" theo nhiễu ngẫu nhiên khi dữ liệu không có tín hiệu thật để học.

Ngoài dự đoán, đề tài triển khai: giải thích mô hình bằng SHAP (toàn cục,
từng bệnh nhân, VÀ tương tác giữa 2 đặc trưng — SHAP Interaction), truy hồi
bệnh nhân tương tự bằng embedding học từ AutoEncoder, phân tích đồng mắc
liên bệnh dựa trên đặc trưng dùng chung, một bước **Dataset Quality
Assessment** tự động (Missing Values, Duplicate, Class Balance, Univariate Leakage Risk Screening, Label Validity, Feature Importance Consistency) chạy trước khi huấn
luyện, và 12 nội dung đánh giá chuyên sâu (Calibration, Error Analysis theo
phân nhóm — có diễn giải y khoa, kiểm định thống kê McNemar VÀ DeLong,
Precision-Recall Curve, Incremental/Staged Ablation, Stratified 5-Fold CV, Bootstrap CI (dựa trên OOF)
(AUC/Brier/F1), SHAP Interaction, **Fairness Analysis** theo giới tính/độ
tuổi (+ **Fairness Mitigation** bằng Nested CV), **Robustness Analysis**
trước nhiễu dữ liệu, Decision Curve Analysis, và đối chiếu benchmark có
trích dẫn) để trả lời câu hỏi "vì sao nên tin kết quả này". Bổ sung 3 ý
tưởng mở rộng (Chương 9): **OOF/CV-based Conformal-style Prediction** (tập
dự đoán hướng tới độ phủ mục tiêu nhưng không tuyên bố đảm bảo
distribution-free hình thức — phát hiện 75,3% ca Hypertension Kaggle "không
chắc chắn" so với 0% ở Diabetes, một bằng chứng độc lập nữa cho luận điểm
xuyên suốt), **Composite Cardiometabolic Risk Score** (kết hợp 3 mô hình
Track A thành 1 bảng nguy cơ đa bệnh cho 1 người), và **Actionable
Recourse** (đề xuất hành động tính toán từ chính mô hình, thay Recommendation
Engine rule-based). Toàn bộ hệ thống được đóng gói trong một Dashboard
Streamlit 11 trang, kiểm chứng trên **4 bộ dữ liệu** (3 bộ Kaggle + 1 bộ
NHANES-derived).

---

## HỆ THỐNG HÌNH MINH HỌA — BẢN BÁO CÁO PHÁT HÀNH

Bản báo cáo phát hành nhúng các hình tiêu biểu từ thư mục `images/` để các kết quả
chính có thể được kiểm chứng trực tiếp khi đọc Markdown/PDF mà không cần mở
Dashboard. Các hình chi tiết còn lại được giữ trong thư mục `images/`.

## CHƯƠNG 1: MỞ ĐẦU

### 1.1. Lý do chọn đề tài

Bệnh mãn tính không lây (tăng huyết áp, tim mạch, đái tháo đường) là nhóm
nguyên nhân gây tử vong hàng đầu toàn cầu và có đặc điểm chung: tiến triển
âm thầm, dễ bỏ sót nếu không tầm soát định kỳ. Học máy có tiềm năng hỗ trợ
tầm soát sớm, nhưng phần lớn công cụ hiện có hoạt động như "hộp đen" và
thiếu khả năng mở rộng sang bệnh mới. Đề tài đặt câu hỏi nghiên cứu:

> Có thể xây dựng một kiến trúc DÙNG CHUNG cho nhiều bệnh khác nhau, vừa dự
> đoán chính xác, vừa giải thích được, vừa hỗ trợ tìm ca bệnh tương tự và gợi
> ý hành động, hay không?

### 1.2. Mục tiêu nghiên cứu

1. Xây dựng Adaptive Data Pipeline dùng chung cho nhiều bài toán y tế.
2. So sánh có hệ thống 5 thuật toán học máy, chọn mô hình tốt nhất theo
   ROC-AUC, kiểm định bằng CV 5-fold.
3. Giải thích mô hình bằng SHAP ở cả hai mức toàn cục và cá thể.
4. Bổ sung nhánh Deep Learning (AutoEncoder) để học biểu diễn bệnh nhân, phục
   vụ truy hồi bệnh nhân tương tự — không thay thế nhánh ML dự đoán.
5. Phân tích đồng mắc liên bệnh bằng kiểm định thống kê thật.
6. Xây dựng bước Dataset Quality Assessment (bao gồm Label Validity Check)
   chạy tự động trước khi huấn luyện, cho cả 3 bệnh.
7. Đánh giá chuyên sâu độ tin cậy của mô hình (không chỉ Accuracy/AUC).
8. Đóng gói toàn bộ thành Dashboard có thể demo trực tiếp.

### 1.3. Phạm vi và giới hạn

Đề tài **không** cam kết triển khai đầy đủ Data Drift Detection và Adaptive
Retraining tự động (cần dữ liệu theo mốc thời gian mà 3 bộ dữ liệu Kaggle
hiện có không có) — đây được trình bày như hướng phát triển tiếp theo, không
phải hạn chế bị che giấu.

### 1.4. Đạo đức nghiên cứu và dữ liệu

Toàn bộ dữ liệu sử dụng trong đề tài là dữ liệu **công khai, đã ẩn danh**:
ba bộ dữ liệu Kaggle (Hypertension, Cardiovascular Disease, Diabetes
Prediction) được công bố công khai cho mục đích nghiên cứu/giáo dục, và bộ
NHANES qua R package `NHANES` là dữ liệu khảo sát sức khỏe cộng đồng do CDC
Hoa Kỳ công bố, đã được ẩn danh hoá theo quy định của cơ quan này trước khi
phát hành công khai (xem `data/raw/NHANES_SOURCE.md`). Đề tài **không thu
thập dữ liệu mới từ người tham gia** (không phỏng vấn, không lấy mẫu, không
theo dõi cá nhân cụ thể), do đó không thuộc phạm vi yêu cầu phê duyệt của
Hội đồng Đạo đức trong nghiên cứu Y sinh (IRB/Ethics Committee) theo thông lệ
quốc tế đối với dữ liệu thứ cấp (secondary data) đã công khai và ẩn danh.

Về giới hạn sử dụng: hệ thống được thiết kế và trình bày xuyên suốt như một
công cụ **hỗ trợ tầm soát/nghiên cứu**, không phải công cụ chẩn đoán y khoa
— khuyến nghị luôn kèm cảnh báo "chỉ mang tính tham khảo, không thay thế
chẩn đoán của bác sĩ" (xem `src/recommend.py`). Nếu trong tương lai đề tài
được mở rộng để thu thập dữ liệu bệnh nhân Việt Nam thật (Chương 6.2), bước
xin phê duyệt Hội đồng Đạo đức của cơ sở y tế liên quan sẽ là điều kiện bắt
buộc trước khi triển khai.

---

## CHƯƠNG 2: PHƯƠNG PHÁP LUẬN VÀ KIẾN TRÚC HỆ THỐNG

### 2.1. Dữ liệu nghiên cứu

| Bộ dữ liệu | Số mẫu (sau làm sạch) | Số đặc trưng | Tỉ lệ dương tính |
|---|---:|---:|---:|
| Tăng huyết áp (`hypertension_dataset.csv`) | 174.982 | 22 | 71,9% |
| Bệnh tim mạch (`cardio_train_cleaned.csv`) | 68.699 | 12 | 49,5% |
| Đái tháo đường (`diabetes_prediction_dataset.csv`) | 96.128 | 8 | 8,8% (mất cân bằng) |

Điểm đặc biệt được khai thác cho phân tích đồng mắc: bộ Tăng huyết áp có sẵn
cột `Diabetes` (Yes/No); bộ Đái tháo đường có sẵn cột `hypertension` và
`heart_disease` (0/1) như đặc trưng đầu vào.

### 2.2. Kiến trúc tổng thể (Hybrid ML + Deep Learning)

```
3 Bộ dữ liệu y tế
      │
      ▼
Adaptive Data Pipeline (config.py — dùng chung, khai báo qua cấu hình)
      │
      ▼
Dataset Quality Assessment (Missing Values, Duplicate, Class Balance,
Univariate Leakage Risk Screening, LABEL VALIDITY, Feature Importance Consistency)
      │
      ├── Nhánh Machine Learning
      │     LogReg / RandomForest / XGBoost / LightGBM / CatBoost
      │     → chọn tốt nhất theo ROC-AUC (CV 5-fold)
      │     → SHAP Explainability (toàn cục + cá thể)
      │
      └── Nhánh Deep Learning
            AutoEncoder (Encoder 32 → Bottleneck 8 → Decoder 32)
            → Patient Embedding 8 chiều
            → Similarity Search (k-NN, cosine)
            → Truy hồi bệnh nhân tương tự → Recommendation Engine

      + Phân tích đồng mắc liên bệnh (đặc trưng dùng chung)
      + Đánh giá chuyên sâu (Calibration, McNemar, DeLong, PR Curve, SHAP
        Interaction, 5-Fold CV, Incremental/Staged Ablation, Fairness, Robustness, DCA, Benchmark)
      + Dashboard Streamlit (10 trang)
```

Điểm khác biệt so với một pipeline học máy thông thường
(`Dataset → Train → Accuracy`) là bước **Dataset Quality Assessment** chạy
ngay sau khi dữ liệu được nạp, TRƯỚC khi huấn luyện bất kỳ mô hình nào —
chi tiết ở mục 2.4.

Nguyên tắc thiết kế cốt lõi: **Deep Learning không thay thế Machine Learning**
trong vai trò dự đoán rủi ro — AutoEncoder chỉ đảm nhận việc học biểu diễn
phục vụ tìm kiếm tương tự, đúng vị trí mà nó mang lại giá trị riêng biệt so
với ML truyền thống trên dữ liệu dạng bảng.

**Ghi chú kỹ thuật trung thực:** do môi trường phát triển không cài đặt được
PyTorch (giới hạn hạ tầng), AutoEncoder được cài đặt bằng
`sklearn.neural_network.MLPRegressor` (kiến trúc 32→8→32, embedding trích
xuất bằng lan truyền tiến thủ công qua nửa encoder) — vẫn là mạng nơ-ron học
sâu thật (học qua backpropagation), chỉ khác thư viện so với đề xuất ban đầu
(PyTorch/TabTransformer). Toàn hệ thống chỉ phụ thuộc vào interface
`find_similar_patients()` trong `src/embedding.py`, nên có thể nâng cấp lên
PyTorch mà không cần đổi phần còn lại.

### 2.3. Adaptive Data Pipeline

Toàn bộ logic xử lý dữ liệu nằm trong MỘT hàm `clean()`/`build_preprocessor()`
dùng chung cho cả 3 bệnh (`src/data_pipeline.py`); sự khác biệt giữa các bệnh
hoàn toàn nằm ở khai báo `DISEASE_CONFIGS` trong `src/config.py` (tên cột,
kiểu đặc trưng, nhãn dương tính). Thêm một bệnh thứ 4 chỉ cần thêm 1 entry
cấu hình, không sửa code xử lý — đây là minh chứng thực nghiệm cho tính
"Adaptive" đã đề xuất trong đề cương.

### 2.4. Dataset Quality Assessment (Data Quality + Label Validity + Univariate Leakage Risk Screening)

Đóng góp phương pháp luận bổ sung so với đề cương ban đầu: một bước kiểm tra
chất lượng dữ liệu tự động, chạy TRƯỚC khi huấn luyện, dùng chung cho cả 3
bệnh (`src/data_quality.py`, config-driven qua trường `defining_features`
trong `config.py`). Sáu kiểm tra được thực hiện, **mỗi kiểm tra có ngưỡng
định lượng tường minh** để mọi kết luận Pass/Warning/Fail đều truy ngược
được về một con số cụ thể:

| Kiểm tra | Tiêu chí định lượng | Trọng số Health Score |
|---|---|---:|
| Missing Values | Pass: <1% \\| Warning: 1-5% \\| Fail: >5% (cột thiếu nhiều nhất) | 15 |
| Duplicate Rows | Pass: <0,5% \\| Warning: 0,5-1% \\| Fail: >1% dòng trùng lặp | 15 |
| Class Balance | Pass: lớp thiểu số ≥20% \\| Warning: 5-20% \\| Fail: <5% | 15 |
| Univariate Leakage Risk Screening | Pass: AUC đơn biến ≤0,90 \\| Warning: 0,90-0,98 \\| Fail: >0,98 | 20 |
| Label Validity | "Có ý nghĩa" nếu Mann-Whitney p<0,05 **VÀ** (\\|Cohen's d\\|≥0,2 **HOẶC** AUC≥0,6). Pass: mọi biến định nghĩa đạt \\| Fail: không biến nào \\| Warning: hỗn hợp | 25 |
| Feature Importance Consistency | Pass: mọi biến định nghĩa nằm trong Top-8 theo Mutual Information \\| Fail: không biến nào \\| Warning: một phần | 10 |

Ngưỡng Cohen's d = 0,2 là mức "negligible effect" theo quy ước kinh điển của
Cohen (1988); kết hợp thêm AUC đơn biến và kiểm định phi tham số Mann-Whitney
U (không giả định phân phối chuẩn) giúp kết luận vững hơn so với chỉ dùng một
chỉ số duy nhất. Điểm **Dataset Health Score** (0-100) — một chỉ số HEURISTIC, trọng số theo
mức độ quan trọng CHỦ QUAN mà nhóm tự gán cho từng kiểm tra, không phải một
thước đo đã chuẩn hoá/kiểm định trong tài liệu khoa học — được tính bằng
tổng trọng số các kiểm tra đạt Pass (100% trọng số) / Warning (50% trọng
số) / Fail (0% trọng số).

**Kết quả (chi tiết ở Notebook 07):**

| Bộ dữ liệu | Dataset Health Score | Kết quả tổng thể |
|---|---:|---|
| Tăng huyết áp | 65,0/100 | ❌ Fail (mất điểm ở Label Validity và Feature Importance Consistency — 2 trọng số cao nhất) |
| Bệnh tim mạch | 100,0/100 | ✅ Pass (đã sửa bug so khớp tên biến hạng mục sau one-hot — xem Chương 8) |
| Đái tháo đường | 77,5/100 | ❌ Fail (mất điểm hoàn toàn ở Duplicate Rows — xem chi tiết dưới) |

Đây là bước biến một phát hiện đơn lẻ (dữ liệu Hypertension có vấn đề) thành
một **tính năng có thể tái sử dụng** cho bất kỳ bộ dữ liệu mới nào được thêm
vào hệ thống — đúng tinh thần "Adaptive" đã đề xuất trong đề cương, áp dụng
cho cả bước kiểm tra chất lượng, không chỉ bước xử lý dữ liệu.

---

## CHƯƠNG 3: THỰC NGHIỆM

### 3.1. Risk Prediction — so sánh 5 mô hình

**Cập nhật phương pháp đánh giá (đợt rà soát Nested CV — xem Chương 8.4):**
toàn bộ số liệu dưới đây (và xuyên suốt Chương 3-4) được tính bằng
**Nested Stratified 5-Fold Cross-Validation (outer=5, inner=3) cho CẢ việc
CHỌN thuật toán lẫn việc ƯỚC LƯỢNG hiệu năng** — không chỉ Out-Of-Fold đơn
thuần như phiên bản trước (vốn chọn thuật toán bằng chính con số OOF sẽ báo
cáo, tiềm ẩn thiên lệch chọn best-of-5 hậu nghiệm). Với mỗi outer fold, thuật
toán được chọn bằng inner CV chỉ trên phần train của fold đó (chưa từng thấy
outer test), sau đó refit và dự đoán trên outer test; preprocessor được fit
lại độc lập trong từng fold để tránh rò rỉ. Mô hình triển khai cuối cùng (dùng
trên Dashboard) vẫn được chọn bằng 1 vòng CV riêng trên 100% dữ liệu rồi huấn
luyện lại trên 100% dữ liệu — nhưng con số ĐÓ (full-data CV) không còn được
dùng làm ước lượng hiệu năng chính thức, chỉ dùng để chọn thuật toán triển
khai. Chi tiết mean±std giữa các outer fold xem mục 4.3e.

| Bệnh | Mô hình tốt nhất | ROC-AUC (Nested Outer OOF) | F1-Score | Precision | Recall |
|---|---|---:|---:|---:|---:|
| Tăng huyết áp | LightGBM | 0,4990 | 0,6666 | 0,7190 | 0,6213 |
| Bệnh tim mạch | CatBoost | 0,8014 | 0,7229 | 0,7497 | 0,6980 |
| Đái tháo đường | CatBoost | 0,9787 | 0,6376 | 0,4897 | 0,9136 |

**Ưu tiên khi diễn giải:** bảng trên dùng để so sánh phương pháp. Khi bàn về
sàng lọc thực tế, cần ưu tiên Track A (không dùng biến xét nghiệm), đặc biệt
Diabetes AUC `0,8299` và NHANES-derived AUC `0,7241`. Diabetes Full Model
`0,9787` là endpoint reconstruction vì dùng HbA1c và glucose máu.

> Sau khi chuyển từ Out-Of-Fold đơn thuần sang Nested CV thật (đợt rà soát
> Chương 8.4), ROC-AUC của Bệnh tim mạch và Đái tháo đường **không đổi** (vì
> CatBoost thắng áp đảo ở mọi outer fold — quy trình chọn mô hình vốn đã ổn
> định), còn Tăng huyết áp thay đổi rất nhỏ (0,4993 → 0,4990) — CHÍNH XÁC là
> dấu hiệu kỳ vọng khi không có thuật toán nào thực sự vượt trội (các thuật
> toán ăn thua ngang nhau quanh mức 0,50), củng cố thêm kết luận Label
> Validity Check ở mục 3.5, không làm thay đổi kết luận nào của đề tài.

> **Lưu ý cách đọc bảng trên:** ROC-AUC, không phải F1 hay Accuracy, được
> dùng làm tiêu chí chọn mô hình chính trong đề tài — vì F1/Accuracy có thể
> bị "thổi phồng" khi dữ liệu mất cân bằng nhãn (Đái tháo đường: tỉ lệ dương
> tính chỉ 8,8%) hoặc khi mô hình thiên về một lớp (Tăng huyết áp: dữ liệu
> có tỉ lệ dương tính 71,9%). Ví dụ rõ nhất: mô hình Tăng huyết áp đạt
> ROC-AUC = 0,4990 — NGANG NGẪU NHIÊN — dù F1-Score (0,6666) và Precision
> (0,7190) trông không tệ; đây chính là lý do một mình F1/Accuracy KHÔNG đủ
> để kết luận mô hình có học được tín hiệu thật hay không.

### 3.2. Giải thích mô hình (SHAP)

* **Đái tháo đường:** `HbA1c_level` và `blood_glucose_level` luôn đứng đầu
  SHAP Summary — khớp tiêu chuẩn chẩn đoán lâm sàng (ADA).
* **Bệnh tim mạch:** huyết áp tâm thu (`ap_hi`), tuổi, cholesterol đóng góp
  lớn nhất — khớp các thang điểm nguy cơ tim mạch kinh điển.
* **Tăng huyết áp:** không đặc trưng nào có SHAP value nổi bật — nhất quán
  với các phát hiện khác về chất lượng dữ liệu (mục 3.4).

### 3.3. Patient Embedding & Similarity (nhánh Deep Learning)

AutoEncoder được huấn luyện riêng cho từng bệnh (tối đa 20.000 mẫu/bệnh vì
lý do thời gian tính toán):

| Bệnh | MSE tái tạo | Số chiều embedding |
|---|---:|---:|
| Tăng huyết áp | 0,2321 | 8 |
| Bệnh tim mạch | 0,0508 | 8 |
| Đái tháo đường | 0,0138 | 8 |

MSE tái tạo thấp hơn nhiều ở Cardio và Diabetes cho thấy AutoEncoder học
được cấu trúc dữ liệu tốt hơn ở hai bộ có tín hiệu thật; ở không gian
embedding 2D (chiếu bằng PCA), hai nhóm nhãn của Cardio/Diabetes tách vùng
tương đối rõ, trong khi Hypertension chồng lấn hoàn toàn.

### 3.4. Phân tích đồng mắc liên bệnh

**(A) Đồng mắc thật, kiểm định Chi-square trong nội bộ 1 bộ dữ liệu:**

| Bộ dữ liệu | So sánh | Nhóm dương | Nhóm âm | χ² | p-value | Kết luận |
|---|---|---:|---:|---:|---:|---|
| Hypertension (Kaggle) | Tỉ lệ THA giữa nhóm có/không tiểu đường | 71,96% | 71,81% | 0,501 | 0,479 | Không có ý nghĩa |
| Diabetes | Tỉ lệ ĐTĐ giữa nhóm có/không THA (tự khai) | 27,96% | 7,21% | 3678,8 | ≈0 | **Có ý nghĩa cao** |
| Diabetes | Tỉ lệ ĐTĐ giữa nhóm có/không bệnh tim (tự khai) | 32,30% | 7,82% | 2798,0 | ≈0 | **Có ý nghĩa cao** |
| Hypertension (NHANES) | Tỉ lệ THA (đo được, ACC/AHA 2017) giữa nhóm có/không ĐTĐ (tự khai) | 51,58% | 33,47% | 59,49 | ≈0 | **Có ý nghĩa cao** |

**Phát hiện đáng chú ý:** đồng mắc Tăng huyết áp × Đái tháo đường **có ý
nghĩa thống kê cao ở NHANES** (dữ liệu thật, huyết áp ĐO ĐƯỢC) nhưng **không
có ý nghĩa ở Hypertension Kaggle** (cùng loại so sánh, nhưng nhãn KHÔNG đo
được) — thêm một bằng chứng độc lập nữa (bên cạnh tương quan, Mutual
Information, SHAP, Label Validity Check, Model Diagnostics, và Robustness
Analysis — Chương 3.5, 4.2, 4.8, 4.9) cho kết luận xuyên suốt: vấn đề nằm ở
CHẤT LƯỢNG nhãn của bộ Hypertension Kaggle, không phải ở việc bệnh tăng
huyết áp không liên
quan gì đến đái tháo đường trên thực tế lâm sàng.

**(B) So sánh xu hướng đặc trưng dùng chung (mức quần thể, 3 cohort độc lập):**

| Bệnh | Tuổi (r, p) | BMI (r, p) | Glucose (r, p) |
|---|---|---|---|
| Hypertension | -0,003 (p=0,164) | -0,001 (p=0,671) | -0,000 (p=0,957) |
| Cardio | 0,240 (p≈0) | 0,190 (p≈0) | 0,090 (p≈0) |
| Diabetes | 0,265 (p≈0) | 0,215 (p≈0) | **0,424 (p≈0)** |

Kết luận: đồng mắc Tăng huyết áp × Đái tháo đường là **có thật và mạnh** khi
xét từ phía bộ dữ liệu Diabetes (khớp y văn về hội chứng chuyển hoá), nhưng
**không quan sát được** từ phía bộ dữ liệu Hypertension — bằng chứng bổ sung
cho nhận định ở mục 3.1/3.5 rằng bộ dữ liệu Hypertension không phản ánh quan
hệ sinh học thật.

### 3.5. Kiểm định tính hợp lệ của nhãn (Label Validity Analysis) — bộ dữ liệu Tăng huyết áp

![Hình 3.5 — Kiểm định tính hợp lệ của nhãn tăng huyết áp.](../images/label_validity_check_v2.png)

*Hình 3.5 — Kiểm định tính hợp lệ của nhãn tăng huyết áp.*

Thay vì kết luận đơn giản "mô hình Tăng huyết áp có kết quả thấp", đề tài
thực hiện một phân tích có cấu trúc để xác định NGUYÊN NHÂN, theo đúng bước
Label Validity Check ở mục 2.4 (tiêu chí định lượng: xem bảng ở mục 2.4).
Bốn nguồn bằng chứng độc lập được đối chiếu:

1. **Tương quan Pearson** của mọi đặc trưng với nhãn ≈ 0 (mục 3.4-B).
2. **Mutual Information** của mọi đặc trưng ≈ 0, không đặc trưng nào nổi bật
   (Notebook 03).
3. **ROC-AUC** của cả 5 mô hình học máy đều ≈ 0,50 (mục 3.1).
4. **Bằng chứng quyết định (Notebook 07 — Label Validity Check):** ngay cả
   `Systolic_BP` và `Diastolic_BP` — chính là hai biến ĐỊNH NGHĨA ra chẩn
   đoán tăng huyết áp về mặt lâm sàng — cũng không cho thấy khác biệt có ý
   nghĩa giữa hai nhóm nhãn theo cả 3 phép đo (Cohen's d, AUC đơn biến,
   Mann-Whitney U test):

   | Biến | Cohen's d | AUC đơn biến | Mann-Whitney p | TB nhóm "High" | TB nhóm "Low" | Kết luận |
   |---|---:|---:|---:|---:|---:|---|
   | Systolic_BP | -0,0058 | 0,5017 | 0,2804 | 134,46 | 134,61 | Không có khác biệt có ý nghĩa |
   | Diastolic_BP | 0,0046 | 0,5013 | 0,3836 | 89,47 | 89,39 | Không có khác biệt có ý nghĩa |

   Cả hai biến đều có \|Cohen's d\| < 0,01 — thấp hơn ngưỡng "negligible
   effect" (0,2) hơn 20 lần; AUC đơn biến ~0,50 (ngang ngẫu nhiên); và
   Mann-Whitney U test cho p>0,28 ở cả hai — không đủ cơ sở bác bỏ giả
   thuyết H0 rằng hai nhóm nhãn có cùng phân phối huyết áp.

**Kết luận:** một chẩn đoán tăng huyết áp thật, theo định nghĩa, phải được
suy ra trực tiếp từ chính trị số huyết áp đo được. Việc ba phép đo thống kê
độc lập (Cohen's d, AUC đơn biến, Mann-Whitney U) đều đồng thuận rằng nhãn
không khác biệt theo huyết áp là bằng chứng loại trừ khả năng "mô hình học
kém" — nguyên nhân hợp lý duy nhất còn lại là **nhãn được sinh ra độc lập với
dữ liệu đầu vào** (dữ liệu tổng hợp/mô phỏng), không phản ánh quan hệ y sinh
học thật.

**Cách trình bày đề tài chủ động lựa chọn:** thay vì báo cáo "Mô hình
Hypertension có kết quả thấp", đề tài trình bày phát hiện này như sau —

> *"Pipeline phát hiện bộ dữ liệu Tăng huyết áp có dấu hiệu mất tính nhất
> quán giữa nhãn và các biến lâm sàng cốt lõi (Label Validity Check —
> mục 2.4, Notebook 07; Cohen's d < 0,01, AUC đơn biến ≈ 0,50, Mann-Whitney
> p > 0,28 ở cả Systolic_BP và Diastolic_BP). Kết quả dự đoán trên bộ dữ liệu
> này cần được diễn giải như một ca kiểm định khả năng phát hiện dữ liệu
> không nhất quán của pipeline, không phải như một kết quả dự đoán bệnh đáng
> tin cậy."*

Việc pipeline **phát hiện đúng** rằng dữ liệu không mang tín hiệu — thay vì
để 5 mô hình overfit và báo cáo một con số Accuracy/F1 trông có vẻ hợp lý
(F1=0,6666 dù ROC-AUC chỉ ngang ngẫu nhiên, xem chú thích ở mục 3.1) — tự nó
là một minh chứng cho tính đúng đắn và thận trọng của phương pháp luận, hơn
là một thất bại của mô hình. Phát hiện này còn được củng cố thêm bởi Model
Diagnostics (mục 4.9): mô hình LightGBM overfit rõ rệt trên chính bộ dữ liệu
này (Gap AUC in-sample − Out-Of-Fold = +0,28) — dấu hiệu kinh điển của việc
mô hình "học vẹt" theo nhiễu khi không có tín hiệu thật để học.

### 3.6. Phát hiện phụ về tính minh bạch dữ liệu — bộ dữ liệu Đái tháo đường

Dataset Quality Assessment (mục 2.4) phát hiện bộ dữ liệu Đái tháo đường có
**3.854 dòng trùng lặp ở dữ liệu thô (3,85%)**, vượt ngưỡng Fail (>1%) của
kiểm tra Duplicate Rows. Các bản ghi trùng lặp này đã được loại bỏ tự động
trong bước tiền xử lý (`clean()` → `drop_duplicates()`, Notebook 01); hệ
thống vẫn ghi nhận và báo cáo hiện tượng này ở bước Dataset Quality
Assessment để đảm bảo **tính minh bạch và khả năng kiểm toán (audit) dữ
liệu** — pipeline không chỉ âm thầm sửa lỗi mà còn lưu vết toàn bộ quá trình
xử lý, cho phép truy vết ngược lại nguồn gốc của mọi thay đổi trên dữ liệu.

### 3.7. External Cohort Evaluation — đối chứng bằng dữ liệu NHANES-derived (CDC)

![Hình 3.7 — Đối chứng độc lập bằng cohort NHANES-derived.](../images/external_validation_v2.png)

*Hình 3.7 — Đối chứng độc lập bằng cohort NHANES-derived.*

Để kiểm chứng trực tiếp kết luận ở mục 3.5 (rằng vấn đề nằm ở CHẤT LƯỢNG dữ
liệu Kaggle, không phải ở phương pháp), đề tài bổ sung một bộ dữ liệu đối
chứng **hoàn toàn độc lập**: NHANES (National Health and Nutrition Examination
Survey — CDC Hoa Kỳ, qua R package `NHANES`, chu kỳ khảo sát 2009-2012),
chạy qua ĐÚNG kiến trúc pipeline hiện có (chỉ thêm 1 entry cấu hình, không sửa
code xử lý — minh chứng thực nghiệm cho tính Adaptive).

**Thiết kế quan trọng:** để tránh bài toán dự đoán vòng tròn (nhãn tăng huyết
áp được suy trực tiếp từ huyết áp đo được theo tiêu chuẩn ACC/AHA 2017:
Systolic≥130 hoặc Diastolic≥80 mmHg), huyết áp KHÔNG được dùng làm đầu vào mô
hình — mô hình dự đoán nguy cơ từ các yếu tố khác (tuổi, BMI, cholesterol,
hút thuốc, vận động, giấc ngủ), đúng bài toán "dự đoán nguy cơ tăng huyết áp
từ yếu tố lối sống" phổ biến trong y văn.

**Kết quả đối chứng:**

| Chỉ số | Bộ Kaggle (tổng hợp) | Bộ NHANES (thật) |
|---|---:|---:|
| Cỡ mẫu | 174.982 | 4.177 (người trưởng thành, complete-case) |
| Mô hình tốt nhất | LightGBM | Logistic Regression |
| ROC-AUC (Nested Outer OOF) | 0,4990 | **0,7288** |
| Label Validity Check | ❌ Fail (Cohen's d < 0,01) | ✅ **Pass** (Cohen's d = 2,05 với BPSysAve) |
| Dataset Health Score | 65,0/100 | 66,7/100* |

*Health Score của NHANES bị trừ điểm ở Missing Values/Duplicate Rows của
DỮ LIỆU THÔ (NHANES gộp nhiều chu kỳ khảo sát nên có bản ghi lặp lại theo ID,
đã được xử lý ở bước làm sạch) — không liên quan đến Label Validity.

**Kết luận đối chứng:** khi áp dụng đúng kiến trúc pipeline lên dữ liệu lâm
sàng thật, (1) Label Validity Check chuyển từ Fail sang Pass với hiệu ứng rất
lớn (Cohen's d = 2,05 — gấp hơn 400 lần bộ Kaggle), và (2) AUC dự đoán tăng
từ mức ngẫu nhiên (0,4990) lên mức có giá trị ứng dụng thực tế (0,7288), dù
KHÔNG dùng huyết áp làm đầu vào. Đáng chú ý, mô hình tốt nhất được CV chọn ở
đây là **Logistic Regression** (mô hình tuyến tính đơn giản nhất trong 5
thuật toán) — nhất quán với cỡ mẫu nhỏ hơn nhiều (4.177 so với 174.982 của
bộ Kaggle), nơi các mô hình phức tạp hơn (cây/ensemble) dễ overfit hơn. Đây
đây là bằng chứng từ một cohort bên ngoài, ủng hộ giả thuyết vấn đề nằm ở bộ
dữ liệu Kaggle cụ thể. Tuy
nhiên, do khác biệt về quần thể, thời kỳ, endpoint và quy trình complete-case,
đây chưa phải xác nhận lâm sàng cuối cùng cho hệ thống.

---

## CHƯƠNG 4: ĐÁNH GIÁ CHUYÊN SÂU

Chương này trả lời trực tiếp câu hỏi: *"Tại sao nên tin rằng mô hình này thực
sự tốt và có giá trị ứng dụng?"* — vượt ra ngoài việc chỉ báo cáo Accuracy/AUC.

### 4.1. Calibration & Brier Score

![Hình 4.1 — Calibration curve và Brier Score.](../images/calibration_curves_v2.png)

*Hình 4.1 — Calibration curve và Brier Score.*

| Bệnh | Brier Score | Đánh giá |
|---|---:|---|
| Tăng huyết áp | 0,2473 | Gần mức ngẫu nhiên (0,25) |
| Bệnh tim mạch | 0,1804 | Khá tốt |
| Đái tháo đường | 0,0560 | Rất tốt |

Ở Diabetes và Cardio, đường Calibration Curve bám tương đối sát đường chéo
45° — xác suất mô hình đưa ra (vd. "72% nguy cơ") phản ánh đúng tỉ lệ mắc
bệnh thực tế trong nhóm đó, không chỉ đúng ở nhãn nhị phân cuối cùng. Toàn
bộ số liệu Chương 4 dùng xác suất **Out-Of-Fold** (mục 3.1) — tức mỗi bệnh
nhân được tính Brier Score bằng xác suất do 1 mô hình CHƯA từng thấy họ dự
đoán, không phải xác suất "lạc quan" từ mô hình đã học chính họ.

### 4.2. Error Analysis theo phân nhóm

Thay vì chỉ báo "sai N ca", đề tài tính riêng False Negative Rate (FNR — tỉ
lệ bỏ sót bệnh nhân thực sự có bệnh) theo nhóm tuổi và nhóm BMI cho từng
bệnh, VÀ diễn giải Ý NGHĨA LÂM SÀNG của từng chênh lệch phát hiện được
(không chỉ dừng ở mô tả số liệu) — chi tiết đầy đủ trong
`reports/advanced_evaluation.json` và Notebook 06:

**Bệnh tim mạch:**
- *Theo tuổi:* FNR cao nhất ở nhóm 40-60 tuổi (16,8%) — cao hơn cả nhóm
  >60 tuổi (7,6%), KHÔNG đơn điệu tăng theo tuổi như trực giác thông thường
  có thể nghĩ. Hợp lý về lâm sàng: nhóm 40-60 tuổi là giai đoạn bệnh tim
  mạch thường ở dạng "cận lâm sàng" (yếu tố nguy cơ đã tích lũy nhưng biểu
  hiện chưa rõ như ở người lớn tuổi có bệnh đã tiến triển), khiến ranh giới
  có/không bệnh mờ hơn — đây cũng chính là nhóm tuổi mà tầm soát tim mạch
  chủ động thường được khuyến nghị nhất trong y văn.
- *Theo BMI:* FNR cao nhất ở nhóm BMI bình thường (17,6%), thấp nhất ở
  nhóm béo phì (10,5%) — mô hình bắt bệnh tốt hơn ở người béo phì nhưng dễ
  bỏ sót hơn ở người cân nặng bình thường. **Ý nghĩa lâm sàng quan trọng:**
  bệnh tim mạch hoàn toàn có thể xảy ra ở người cân nặng bình thường (di
  truyền, hút thuốc, rối loạn lipid máu, tăng huyết áp không liên quan béo
  phì — nhóm "nguy cơ tim mạch ở người gầy" được y văn ghi nhận là dễ bị bỏ
  qua). Mô hình có thể đang dựa quá nhiều vào BMI như một yếu tố đại diện
  cho nguy cơ tổng thể — bác sĩ không nên loại trừ nguy cơ tim mạch chỉ vì
  bệnh nhân có BMI bình thường.

**Tăng huyết áp (NHANES, dữ liệu thật):** mô hình bỏ sót bệnh nhân ở nhóm
<40 tuổi nhiều hơn hẳn nhóm >60 tuổi (FNR 15,7% so với 2,7%) — khớp với
dịch tễ học (tỉ lệ tăng huyết áp tăng mạnh theo tuổi do xơ cứng thành mạch
tích lũy dần), khiến mô hình học được "tuổi cao → nguy cơ cao" như một tín
hiệu mạnh. **Ý nghĩa lâm sàng:** người trẻ bị tăng huyết áp (thường do
nguyên nhân thứ phát — bệnh thận, di truyền, béo phì sớm, khác cơ chế với
tăng huyết áp do tuổi già) lại chính là nhóm hưởng lợi nhiều nhất từ phát
hiện sớm (trước khi tổn thương cơ quan đích tích lũy nhiều năm), nhưng cũng
là nhóm mô hình dễ bỏ sót nhất — cần lưu ý khi diễn giải kết quả cho bệnh
nhân trẻ, không nên loại trừ nguy cơ chỉ vì tuổi còn nhỏ.

**Đái tháo đường:** không phát hiện chênh lệch FNR đáng kể (>3 điểm %) giữa
các nhóm tuổi/BMI — hợp lý vì HbA1c/glucose máu (gần như định nghĩa ra chẩn
đoán) chi phối kết quả mạnh hơn nhiều so với tuổi/BMI, nên mô hình không có
xu hướng bỏ sót tập trung vào một nhóm nhân khẩu học cụ thể.

### 4.3. Kiểm định thống kê — McNemar Test

So sánh mô hình #1 (AUC Out-Of-Fold cao nhất) và #2 tại ngưỡng phân loại cố
định 0,5 — nhờ đã lưu sẵn xác suất out-of-fold của cả 5 thuật toán (cùng
cách chia fold) từ bước huấn luyện, kiểm định này không cần huấn luyện lại
mô hình.

| Bệnh | So sánh | Thống kê McNemar | p-value | Kết luận |
|---|---|---:|---:|---|
| Tăng huyết áp | LightGBM vs CatBoost | 56,67 | <0,0001 | Khác biệt có ý nghĩa (nhưng cả hai đều ≈ ngẫu nhiên, không có giá trị thực tiễn) |
| Bệnh tim mạch | CatBoost vs RandomForest | 1,19 | **0,2757** | **KHÔNG đủ ý nghĩa thống kê (p>0,05)** |
| Đái tháo đường | CatBoost vs XGBoost | 3641,99 | <0,0001 | Khác biệt có ý nghĩa |

**Phát hiện quan trọng:** ở Bệnh tim mạch, CatBoost (AUC=0,8014) được chọn là
"tốt nhất", nhưng McNemar Test với RandomForest (AUC=0,8003) cho p=0,2757 —
**không đủ bằng chứng thống kê** để khẳng định CatBoost thực sự vượt trội ở
mức nhãn dự đoán 0/1. Đề tài trình bày trung thực phát hiện này thay vì
khẳng định một cách quá tự tin.

### 4.3b. DeLong Test — so sánh trực tiếp 2 giá trị AUC

McNemar ở trên chỉ so sánh nhãn dự đoán tại 1 ngưỡng cố định (0,5). DeLong
Test (Sun & Xu, 2014 — thuật toán midrank nhanh) so sánh trực tiếp 2 giá trị
AUC dựa trên **toàn bộ đường cong ROC**, kiểm định chuẩn mực hơn cho câu hỏi
"AUC A có thực sự khác AUC B không?".

| Bệnh | So sánh | AUC #1 vs #2 | z-statistic | p-value | Kết luận |
|---|---|---|---:|---:|---|
| Tăng huyết áp | LightGBM vs CatBoost | 0,4993 vs 0,4989 | 0,230 | 0,8179 | KHÔNG có ý nghĩa |
| Bệnh tim mạch | CatBoost vs RandomForest | 0,8014 vs 0,8003 | 3,305 | **0,0010** | **CÓ ý nghĩa** |
| Đái tháo đường | CatBoost vs XGBoost | 0,9787 vs 0,9779 | 6,086 | <0,0001 | CÓ ý nghĩa |

**Phát hiện đáng chú ý nhất của mục này:** ở Bệnh tim mạch, hai kiểm định
cho kết luận **NGƯỢC NHAU** — McNemar (p=0,2757, không ý nghĩa) nhưng DeLong
(p=0,0010, có ý nghĩa)! Điều này hoàn toàn hợp lý về mặt thống kê: McNemar
chỉ nhìn vào nhãn dự đoán cuối cùng tại ngưỡng 0,5 (mất thông tin), trong khi
DeLong dùng toàn bộ phân phối xác suất dự đoán (giữ nguyên thông tin). Đây là
minh chứng thực nghiệm rõ ràng cho việc **vì sao cần cả hai loại kiểm định**
thay vì chỉ dùng một — một phát hiện có giá trị phương pháp luận, không phải
ngẫu nhiên trùng hợp.

### 4.3c. Precision-Recall Curve & Average Precision

Bổ sung cho ROC-AUC vì cả 3 bài toán đều mất cân bằng nhãn ở mức độ khác
nhau (Diabetes mất cân bằng nặng nhất, 8,8% dương tính) — ROC-AUC có thể
"lạc quan giả" trong tình huống này, trong khi Precision-Recall Curve phản
ánh đúng hơn hiệu năng trên lớp thiểu số (bệnh nhân có nguy cơ).

| Bệnh | Average Precision | Baseline (tỉ lệ dương tính) | Gấp bao nhiêu lần ngẫu nhiên |
|---|---:|---:|---:|
| Tăng huyết áp | 0,7177 | 0,7188 | 1,00× (= ngẫu nhiên) |
| Bệnh tim mạch | 0,7830 | 0,4950 | 1,58× |
| Đái tháo đường | 0,8866 | 0,0882 | **10,05×** |

Ở Đái tháo đường — bài toán mất cân bằng nặng nhất — Average Precision cao
gấp hơn 10 lần một mô hình đoán ngẫu nhiên, bằng chứng mô hình vẫn hữu ích
thực sự trên lớp thiểu số, không chỉ nhờ ROC-AUC bị thổi phồng bởi mất cân
bằng nhãn. Ngược lại, ở Tăng huyết áp, Average Precision gần NHƯ BẰNG ĐÚNG
baseline (0,7177 so với 0,7188) — thêm một góc nhìn xác nhận mô hình không
có giá trị dự đoán thực sự trên bộ dữ liệu này, nhất quán với mọi phân tích
khác trong đề tài.

### 4.3d. SHAP Interaction — tương tác giữa 2 đặc trưng

SHAP Summary thông thường (mục 3.2) chỉ cho biết từng đặc trưng riêng lẻ
quan trọng thế nào. SHAP Interaction Values đi xa hơn: ảnh hưởng của đặc
trưng A lên nguy cơ có THAY ĐỔI tùy theo giá trị của đặc trưng B hay không.
Giới hạn kỹ thuật quan trọng: `TreeExplainer.shap_interaction_values` của
thư viện `shap` chỉ hỗ trợ ổn định cho mô hình dựa trên scikit-learn/XGBoost/
LightGBM — **không hỗ trợ CatBoost** ở phiên bản hiện tại. Vì CatBoost là mô
hình tốt nhất ở Cardio và Diabetes, phân tích này chỉ áp dụng được cho
Tăng huyết áp (mô hình tốt nhất là LightGBM):

> Cặp đặc trưng tương tác mạnh nhất ở Tăng huyết áp: **Triglycerides ×
> Glucose** (giá trị tương tác trung bình = 0,0044) — nghĩa là ảnh hưởng của
> Triglycerides lên nguy cơ dự đoán thay đổi tùy theo mức Glucose, không đơn
> thuần cộng dồn độc lập như SHAP summary thông thường ngụ ý. Lưu ý: đây là
> tương tác mà mô hình HỌC ĐƯỢC từ dữ liệu, không phải bằng chứng quan hệ
> sinh lý thật — nhất quán với phát hiện xuyên suốt đề tài rằng bộ dữ liệu
> này không mang tín hiệu lâm sàng thật, nên các tương tác học được nhiều
> khả năng phản ánh cấu trúc ngẫu nhiên của quá trình sinh dữ liệu tổng hợp.

### 4.3e. Nested Stratified 5-Fold Cross-Validation — chi tiết theo từng outer fold

![Hình 4.3e — Chi tiết Nested Stratified 5-Fold CV theo outer fold.](../images/cv_5fold_detail_v2.png)

*Hình 4.3e — Chi tiết Nested Stratified 5-Fold CV theo outer fold.*

Đây là phương pháp đánh giá **chính thức** của toàn bộ đề tài (mục 3.1,
cập nhật Nested CV — Chương 8.4). Bảng dưới đối chiếu mean±std giữa các
outer fold với AUC gộp Nested Outer OOF (con số chính thức dùng xuyên suốt
báo cáo):

| Bệnh | Thuật toán được chọn mỗi outer fold | AUC (mean ± std giữa outer fold) | AUC gộp Nested Outer OOF |
|---|---|---:|---:|
| Tăng huyết áp | RandomForest, CatBoost×4 (không ổn định — không có thuật toán vượt trội thật) | 0,4988 ± 0,0033 | 0,4990 |
| Bệnh tim mạch | CatBoost (cả 5 fold) | 0,8015 ± 0,0055 | 0,8014 |
| Đái tháo đường | CatBoost (cả 5 fold) | 0,9787 ± 0,0012 | 0,9787 |
| Tăng huyết áp (NHANES) | Logistic Regression (cả 5 fold) | 0,7293 ± 0,0170 | 0,7288 |

Độ lệch chuẩn nhỏ (≤0,0055) ở Bệnh tim mạch/Đái tháo đường cho thấy kết quả
ổn định, không phụ thuộc may rủi vào cách chia fold cụ thể — và CatBoost
thắng ở CẢ 5/5 outer fold, nghĩa là bước "chọn thuật toán" hầu như không có
rủi ro thiên lệch trong 2 trường hợp này (nested hay không nested đều cho
cùng kết quả). Ngược lại, **Tăng huyết áp (Kaggle) là ví dụ rõ nhất cho lý do
cần Nested CV**: thuật toán "thắng" đổi giữa các outer fold (RandomForest ở
fold đầu, CatBoost ở 4 fold sau) dù chênh lệch hiệu năng giữa chúng gần như
bằng 0 — đúng như kỳ vọng khi dữ liệu không có tín hiệu thật (mục 3.5): khi
mọi thuật toán đều ở mức ngẫu nhiên, "thuật toán thắng" chỉ là nhiễu thống
kê, và một quy trình đánh giá không nested (chọn cố định 1 thuật toán rồi
báo cáo đúng con số đó) sẽ ĐÁNH GIÁ THẤP mức độ bất định này. Bộ NHANES có độ
lệch chuẩn lớn hơn hẳn (±0,017) — hợp lý vì cỡ mẫu nhỏ hơn nhiều (4.177 so
với hàng chục nghìn ở 3 bộ Kaggle); đây cũng chính là lý do CV chọn Logistic
Regression (mô hình đơn giản, ít có xu hướng overfit trên cỡ mẫu nhỏ) làm mô
hình tốt nhất cho bộ này thay vì một thuật toán ensemble phức tạp hơn.

### 4.3f. Bootstrap Confidence Interval — AUC, Brier Score, F1-Score

Bổ sung khoảng tin cậy 95% cho CẢ 3 chỉ số chính (không chỉ riêng AUC như
bản trước), bằng cách resample có hoàn lại 1000 lần trên toàn bộ dữ liệu
Out-Of-Fold. Cả 3 chỉ số dùng CHUNG một bộ chỉ số resample ở mỗi lần lặp
(đúng thực hành thống kê chuẩn cho bootstrap đa chỉ số), cho phép so sánh
trực tiếp độ "rộng/hẹp" của khoảng tin cậy giữa các chỉ số.

| Bệnh | ROC-AUC (95% CI) | Brier Score (95% CI) | F1-Score (95% CI) |
|---|---|---|---|
| Tăng huyết áp | 0,4990 (0,4960–0,5020) | 0,2478 (0,2477–0,2480) | 0,6666 (0,6643–0,6687) |
| Bệnh tim mạch | 0,8014 (0,7981–0,8051) | 0,1804 (0,1787–0,1819) | 0,7229 (0,7191–0,7267) |
| Đái tháo đường | 0,9787 (0,9775–0,9797) | 0,0560 (0,0551–0,0569) | 0,6376 (0,6302–0,6449) |
| Tăng huyết áp (NHANES) | 0,7288 (0,7131–0,7439) | 0,2114 (0,2060–0,2170) | 0,5948 (0,5739–0,6140) |

**Diễn giải:** khoảng tin cậy AUC của 3 bộ Kaggle rất hẹp (độ rộng
0,003-0,007) nhờ cỡ mẫu lớn (68.699-174.982 dòng), trong khi bộ NHANES có
khoảng rộng hơn hẳn (0,031) do cỡ mẫu nhỏ hơn nhiều (4.177 dòng) — nhất
quán với độ lệch chuẩn lớn hơn đã thấy ở mục 4.3e. Đáng chú ý: khoảng tin
cậy AUC của Hypertension (Kaggle) là [0,4960, 0,5020] — CHỨA ĐÚNG giá trị
0,5 (ngẫu nhiên hoàn toàn) bên trong, là bằng chứng thống kê chặt chẽ nhất
(không chỉ điểm ước lượng mà cả khoảng tin cậy) rằng mô hình này không có
khả năng phân biệt tốt hơn việc tung đồng xu.

### 4.4. Incremental/Staged Ablation (trước đây gọi là "Ablation Study" — đổi tên vì đây là ablation CỘNG DẦN theo giai đoạn, không phải bỏ từng đặc trưng một)

![Hình 4.4 — Incremental/Staged Ablation.](../images/ablation_study_v2.png)

*Hình 4.4 — Incremental/Staged Ablation.*

Mỗi giai đoạn dưới đây được đánh giá bằng Nested Stratified 5-Fold CV (Nested
Outer OOF cho giai đoạn cuối, Out-Of-Fold thường cho 2 giai đoạn đầu vì chưa
có bước chọn thuật toán) độc lập, thay cho 1 lần chia 80/20 duy nhất của
phiên bản trước — xem mục 3.1. Giai đoạn cuối ("+ Thuật toán tốt nhất") tái
sử dụng đúng con số Nested Outer OOF chính thức đã tính ở mục 3.1 (không
tính lại, tránh trùng lặp tính toán).

| Giai đoạn | AUC — Hypertension | AUC — Cardio | AUC — Diabetes |
|---|---:|---:|---:|
| Baseline (3 đặc trưng số + Logistic Regression) | 0,4989 | 0,6706 | 0,9255 |
| + Toàn bộ đặc trưng (one-hot đầy đủ) + LogReg | 0,4934 | 0,7917 | 0,9618 |
| + Thuật toán tốt nhất = Full Model chính thức | 0,4990 | 0,8014 | 0,9787 |

Ở Cardio, bước "+ Toàn bộ đặc trưng" đóng góp +0,121 AUC trong khi bước "+
thuật toán tốt nhất" chỉ đóng góp thêm +0,010 — cho thấy **Feature
Engineering đóng góp nhiều hơn việc chọn thuật toán phức tạp**, một kết luận
có giá trị phương pháp luận. Ở Hypertension, AUC không cải thiện có ý nghĩa
qua bất kỳ giai đoạn nào (thậm chí GIẢM nhẹ ở giai đoạn 2 rồi mới tăng lại ở
giai đoạn 3) — nhất quán với Chương 3.5 rằng dữ liệu không mang tín hiệu thật
để bất kỳ giai đoạn nào có thể khai thác thêm.

**Kiểm chứng độ ổn định — lặp lại qua 5 seed (42, 1, 7, 123, 2024) của
Stratified 5-Fold CV (Repeated K-Fold):** để trả lời câu hỏi "kết quả
ablation có ổn định hay do may rủi ở cách chia fold cụ thể", 3 giai đoạn
được lặp lại cho Cardio, Diabetes, Hypertension-NHANES (bỏ qua Hypertension
Kaggle vì đã có đủ bằng chứng dữ liệu vô nghĩa, lặp lại không mang thêm
thông tin mới):

| Giai đoạn | Cardio (mean ± std) | Diabetes (mean ± std) | Hypertension NHANES (mean ± std) |
|---|---:|---:|---:|
| Baseline (3 đặc trưng số + LogReg) | 0,6707 ± 0,0000 | 0,9255 ± 0,0000 | 0,7061 ± 0,0004 |
| + Toàn bộ đặc trưng (one-hot) + LogReg | 0,7918 ± 0,0001 | 0,9618 ± 0,0000 | 0,7275 ± 0,0008 |
| + Thuật toán tốt nhất | 0,8015 ± 0,0002 | 0,9786 ± 0,0001 | 0,7275 ± 0,0008 |

**Phát hiện quan trọng:** cả 3 bộ dữ liệu đều CỰC KỲ ổn định (std ≤0,0008)
— củng cố mạnh mẽ độ tin cậy của kết quả gốc, kể cả bộ NHANES (vốn có độ
lệch chuẩn lớn hơn ở mục 4.3e khi đo qua 5 fold của MỘT seed — nhưng khi
lặp lại qua NHIỀU seed, trung bình lại rất ổn định). Đáng chú ý: ở NHANES,
giai đoạn "+ Thuật toán tốt nhất" cho kết quả **giống hệt** giai đoạn "+
Toàn bộ đặc trưng + LogReg" (0,7275 ± 0,0008 ở cả hai) — vì Logistic
Regression chính là thuật toán được chọn là tốt nhất cho bộ này (mục 3.7),
không phải một thuật toán ensemble phức tạp hơn. Đây là bằng chứng ablation
trực tiếp cho nhận định "mô hình đơn giản hơn phù hợp hơn trên cỡ mẫu nhỏ" —
nhất quán hoàn toàn với việc CV đã tự động chọn đúng mô hình này (mục 3.7),
không cần suy luận gián tiếp qua so sánh riêng như phiên bản báo cáo trước.

**Đánh giá định tính cấp hệ thống — đóng góp của từng thành phần ngoài dự
đoán:** khác với Incremental/Staged Ablation số liệu ở trên (đo AUC), các thành phần dưới
đây (SHAP, Patient Embedding, Calibration, Fairness Mitigation) là công cụ
**giải thích/đánh giá/hậu xử lý**, không phải đặc trưng đầu vào của mô hình —
loại bỏ chúng không làm thay đổi AUC (không có gì để đo bằng con số), mà làm
mất một NĂNG LỰC cụ thể của hệ thống. Bảng dưới đây đánh giá đóng góp theo
hướng định tính (mất gì nếu bỏ), phù hợp hơn để đánh giá các thành phần này:

| Thành phần | Nếu loại bỏ, hệ thống mất gì |
|---|---|
| **SHAP (Explainable AI)** | Mất khả năng giải thích VÌ SAO một bệnh nhân cụ thể được dự đoán nguy cơ cao — bác sĩ/người dùng chỉ thấy một con số xác suất "hộp đen", không biết yếu tố nào đóng góp nhiều nhất để tư vấn can thiệp đúng trọng tâm. |
| **Patient Embedding (AutoEncoder + Similarity Search)** | Mất khả năng tìm bệnh nhân tương tự và học biểu diễn phi tuyến — đây là nhánh Deep Learning duy nhất của kiến trúc Hybrid; loại bỏ đồng nghĩa quay lại một hệ thống thuần Machine Learning, mất đúng điểm mới cốt lõi đã đề xuất trong đề cương. |
| **Calibration Check** | Mất khả năng biết xác suất mô hình đưa ra có ĐÁNG TIN không (vd. "72% nguy cơ" có thực sự nghĩa là 72% người tương tự mắc bệnh) — chỉ còn biết nhãn 0/1 cuối cùng, không đủ để bác sĩ ra quyết định lâm sàng dựa trên mức độ chắc chắn. |
| **Fairness Mitigation (Threshold theo nhóm)** | Mất khả năng giảm chênh lệch đối xử giữa các nhóm nhân khẩu học — hệ thống vẫn dự đoán được nhưng khuếch đại chênh lệch giới tính gần gấp đôi so với dịch tễ thật (mục 4.6/4.7) mà không có cơ chế xử lý. |
| **Dataset Quality Assessment** | Mất khả năng tự phát hiện dữ liệu có vấn đề TRƯỚC khi huấn luyện — quay lại rủi ro huấn luyện mô hình trên dữ liệu vô nghĩa (như bộ Hypertension Kaggle) mà không biết, có thể báo cáo AUC/F1 sai lệch mà không tự phát hiện được. |

Đóng góp lớn nhất về mặt học thuật của đề tài nằm ở việc **kết hợp cả 2 loại
ablation** (định lượng cho phần dự đoán, định tính cho phần hỗ trợ quyết
định) — phản ánh đúng bản chất đề tài: không chỉ là một mô hình dự đoán, mà
là một hệ thống hỗ trợ quyết định nhiều thành phần.

### 4.5. Đối chiếu với nghiên cứu đã công bố (Benchmark)

![Hình 4.5 — So sánh ROC-AUC giữa các mô hình.](../images/model_comparison_auc_v2.png)

*Hình 4.5 — So sánh ROC-AUC giữa các mô hình.*

| Bệnh | Kết quả đề tài | Nghiên cứu đối chứng | AUC đối chứng |
|---|---:|---|---:|
| Đái tháo đường | CatBoost, AUC 0,9787 | *Healthcare* 13(20):2588 (2025), Random Forest, cùng bộ dữ liệu Kaggle 100.000 dòng | 0,998 |
| Bệnh tim mạch | CatBoost, AUC 0,8014 | PMC10036320 (2023), XGBH, đúng bộ dữ liệu Kaggle 70.000 dòng (sulianova) | 0,81 (baseline risk score: 0,65) |
| Tăng huyết áp | LightGBM, AUC 0,4990 | Qatar Biobank (PLOS ONE), Logistic Regression, **dữ liệu NHANES-derived** | 0,87 |
| | | NHANES 2017-2020 (PMC10510409), Fusion model, **dữ liệu NHANES-derived** | 0,966 |
| | | Henry Ford FIT Project (PMC5905952), Random Tree Forest, **dữ liệu đo gắng sức thật** | 0,93 |

Kết quả Đái tháo đường và Bệnh tim mạch đều nằm trong khoảng hợp lý so với
các nghiên cứu độc lập dùng đúng/cùng họ bộ dữ liệu — củng cố độ tin cậy của
pipeline. Ba nghiên cứu đối chứng cho Tăng huyết áp đều dùng **dữ liệu lâm
sàng thật** và đạt AUC 0,87–0,966, chứng minh bài toán tăng huyết áp về bản
chất CÓ THỂ dự đoán được — khẳng định lại rằng AUC≈0,50 trên bộ dữ liệu Kaggle
cụ thể trong đề tài là vấn đề của dữ liệu, không phải của phương pháp.

### 4.6. Fairness Analysis — công bằng giữa các nhóm bệnh nhân

![Hình 4.6 — So sánh hiệu năng giữa các bài toán.](../images/cross_disease_comparison_v2.png)

*Hình 4.6 — So sánh hiệu năng giữa các bài toán.*

Bổ sung theo góp ý phản biện: mô hình tốt không chỉ cần chính xác trung bình,
mà cần công bằng giữa các nhóm nhân khẩu học. Đề tài dùng 2 chỉ số kinh điển
trong tài liệu Fairness ML (theo quy ước thư viện Fairlearn, ngưỡng tham khảo
0,10 — không phải chuẩn pháp lý bắt buộc):

- **Equal Opportunity Difference (EOD):** chênh lệch Recall/Sensitivity giữa
  các nhóm giới tính — quan trọng hơn Accuracy trong y tế vì Recall thấp ở
  một nhóm nghĩa là nhóm đó dễ bị bỏ sót bệnh hơn.
- **Demographic Parity Difference (DPD):** chênh lệch tỉ lệ được dự đoán
  dương tính giữa các nhóm.

| Bệnh | EOD (giới tính) | DPD (giới tính) | Đánh giá |
|---|---:|---:|---|
| Tăng huyết áp (Kaggle) | 0,0282 | 0,0278 | ✅ Rất công bằng (nhưng AUC≈0,50 nên ít ý nghĩa thực tiễn) |
| Bệnh tim mạch | 0,0062 | 0,0004 | ✅ Công bằng |
| Đái tháo đường | 0,0315 | 0,0473 | ✅ Trong ngưỡng chấp nhận được |
| Tăng huyết áp (NHANES) | 0,0984 | **0,1962** | ⚠️ EOD sát ngưỡng; **DPD gần 20%** |

**Phát hiện cần nêu trung thực (lượng hoá trên TOÀN BỘ dữ liệu qua xác suất
Out-Of-Fold, đáng tin cậy hơn hẳn so với chỉ đo trên 20% tập test giữ lại
như phiên bản trước):** tỉ lệ mắc bệnh THẬT chênh 9,6 điểm % giữa 2 giới
(Nam 40,4% vs Nữ 30,8%), nhưng mô hình dự đoán dương tính chênh tới 19,6
điểm % (Nam 56,4% vs Nữ 36,8%) — **gấp đôi chênh lệch thật**. Cụ thể, False
Positive Rate ở Nam (45,2%) cao hơn gần gấp đôi Nữ (25,1%). Điều này cho
thấy mô hình không chỉ phản ánh khác biệt dịch tễ thật mà còn **khuếch đại**
chênh lệch đó — cần được xử lý, không chỉ ghi nhận và bỏ qua vì Equal
Opportunity Difference vẫn dưới ngưỡng 0,10.

### 4.7. Fairness Mitigation (đề xuất) — FPR Disparity Reduction theo giới tính

Sau khi phát hiện chênh lệch ở mục 4.6, đề tài không dừng lại ở việc ghi nhận
mà thử nghiệm một giải pháp: **hiệu chỉnh ngưỡng quyết định riêng theo từng
nhóm giới tính** (post-processing, không cần huấn luyện lại mô hình) —
tương đương kỹ thuật ThresholdOptimizer của thư viện Fairlearn. Thay vì dùng
chung ngưỡng 0,5 cho mọi nhóm, tìm ngưỡng riêng cho Nam và Nữ sao cho False
Positive Rate giữa 2 nhóm gần bằng nhau — gọi đúng là **"FPR disparity
reduction"**, KHÔNG phải "Equalized Odds" (Hardt et al., 2016), vì Equalized
Odds đòi hỏi tối ưu ĐỒNG THỜI cả True Positive Rate và False Positive Rate,
trong khi ở đây TPR chỉ được báo cáo (tpr_gap) để theo dõi, không đưa vào
mục tiêu tối ưu.

**Cập nhật phương pháp (khắc phục hạn chế đã nêu ở bản trước):** ngưỡng
được tìm và đánh giá bằng **Nested Stratified 5-Fold Cross-Validation** —
mỗi fold, ngưỡng tối ưu CHỈ được xác định trên phần "fit", rồi ĐÁNH GIÁ trên
phần "eval" độc lập (chưa từng dùng để xác định ngưỡng), khác với bản trước
(dùng chung 1 tập Out-Of-Fold cho cả việc tìm ngưỡng lẫn đánh giá kết quả).
Kết quả báo cáo dưới dạng mean ± std giữa 5 fold, phản ánh cả hiệu quả VÀ độ
ổn định thực sự của việc mitigation — không còn là con số lạc quan do dùng
chung dữ liệu.

| Chỉ số | Trước (ngưỡng chung 0,5) | Sau (ngưỡng riêng: Nam=0,576, Nữ=0,430) |
|---|---:|---:|
| FPR Gap | 0,2014 ± 0,045 | **0,0362 ± 0,030** |
| DP Gap (Demographic Parity) | 0,1962 ± 0,034 | **0,0381 ± 0,027** |
| TPR Gap (Equal Opportunity) | 0,0983 ± 0,039 | 0,1415 ± 0,048 |

Kết quả (đánh giá trung thực trên dữ liệu chưa từng dùng để xác định
ngưỡng) cho thấy việc dùng ngưỡng riêng theo giới tính vẫn giảm đáng kể
chênh lệch False Positive Rate (từ 0,2014 xuống 0,0362, ~82%) và Demographic
Parity Gap (từ 0,1962 xuống 0,0381, ~81%) — thấp hơn con số lạc quan của
cách đo cũ (dùng chung dữ liệu, gần như về 0) nhưng vẫn là một cải thiện
thực chất và có ý nghĩa. Đổi lại, Equal Opportunity Difference tăng nhẹ (từ
0,098 lên 0,142) — phản ánh đánh đổi kinh điển giữa các tiêu chí công bằng,
phù hợp với lý thuyết Fairness ML: không thể đồng thời tối ưu tất cả các
chỉ số công bằng khi phân phối dữ liệu giữa các nhóm khác nhau (định lý bất
khả thi về công bằng — impossibility theorem, Kleinberg et al. 2016).

**Hạn chế còn lại:** Nested 5-Fold CV đã khắc phục hạn chế "dùng chung dữ
liệu để tìm và đánh giá ngưỡng" của phiên bản trước (proof-of-concept), cho
số liệu trung thực hơn (không còn lạc quan hoá). Hạn chế còn lại: việc chia
5 fold khiến mỗi nhóm giới tính trong từng fold có cỡ mẫu nhỏ hơn (đặc biệt
với bộ NHANES vốn đã ít dữ liệu), thể hiện qua độ lệch chuẩn khá lớn giữa
các fold (vd. FPR Gap std=0,030) — cần thêm dữ liệu hoặc gộp nhiều bộ dữ
liệu tương tự để ước lượng ổn định hơn khi triển khai thực tế. Kết quả chính
của đề tài (mục 3.1) vẫn là mô hình được đánh giá theo quy trình chuẩn
5-Fold CV với ngưỡng mặc định 0,5; phần này chỉ là một phân tích bổ sung
chứng minh khả năng cải thiện, không thay thế kết quả chính.

### 4.8. Robustness Analysis — ổn định khi dữ liệu bị nhiễu

![Hình 4.8 — Kiểm tra độ ổn định/overfitting.](../images/overfitting_check_v2.png)

*Hình 4.8 — Kiểm tra độ ổn định/overfitting.*

Mô phỏng nhiễu Gauss (tỉ lệ theo độ lệch chuẩn từng đặc trưng, mức 0-30%).
Đây là kiểm tra Robustness sơ bộ (perturbation test), KHÔNG thay thế giám
sát Data Drift thật trên dữ liệu production theo thời gian (đã nêu ở Chương
6 — hướng phát triển).

**Lưu ý phương pháp quan trọng:** vì mô hình triển khai cuối cùng nay được
huấn luyện trên 100% dữ liệu (mục 3.1), cột "AUC gốc" (0% nhiễu) dưới đây là
AUC **in-sample** (mô hình dự đoán lại chính dữ liệu đã học), có thể lạc
quan hơn một chút so với AUC Out-Of-Fold chính thức. Phần đáng tin cậy nhất
để đọc ở bảng này là **ĐỘ SỤT GIẢM tương đối** khi tăng nhiễu, không phải
giá trị AUC tuyệt đối ở cột đầu.

| Bệnh | AUC gốc (in-sample) | AUC Nested Outer OOF (đối chiếu) | AUC giảm tối đa (nhiễu 30%) | Đánh giá |
|---|---:|---:|---:|---|
| Tăng huyết áp (Kaggle) | 0,7814 | 0,4990 | **0,2511** | ⚠️ **Nhạy cảm với nhiễu** |
| Bệnh tim mạch | 0,8164 | 0,8014 | 0,0216 | ✅ Ổn định |
| Đái tháo đường | 0,9849 | 0,9787 | 0,0362 | ✅ Ổn định |
| Tăng huyết áp (NHANES) | 0,7325 | 0,7288 | 0,0076 | ✅ Ổn định |

**Phát hiện quan trọng, nhất quán với toàn bộ đề tài:** Cardio, Diabetes và
NHANES giữ AUC giảm dưới 0,04 ngay cả ở mức nhiễu 30% độ lệch chuẩn — cho
thấy các mô hình này không quá nhạy cảm với sai số đo lường nhỏ. NGƯỢC LẠI,
Hypertension (Kaggle) giảm tới 0,2511 — mô hình LightGBM ở đây đã "học vẹt"
theo đúng nhiễu ngẫu nhiên cụ thể trong dữ liệu huấn luyện (khớp hoàn toàn
với Gap Overfitting +0,28 ở mục 4.9): khi thêm MỘT LỚP nhiễu khác (nhân
tạo, do đề tài mô phỏng) chồng lên trên nhiễu gốc (đã có sẵn trong nhãn),
mô hình mất khả năng "khớp" theo đúng kiểu nhiễu ban đầu và AUC rơi mạnh.
Đây là một bằng chứng độc lập khác (bên cạnh tương quan, MI, SHAP, Label
Validity, Model Diagnostics, đồng mắc NHANES) cùng chỉ về một kết luận: bộ
Hypertension Kaggle không có tín hiệu thật để mô hình học.

### 4.9. Model Diagnostics — Data Leakage, Overfitting, Underfitting

Kiểm tra 3 vấn đề kinh điển cho MỌI mô hình (cả Track A và Track B, xem
Chương 7). **Cập nhật theo phương pháp 5-Fold CV (mục 3.1):** không còn khái
niệm "AUC train vs AUC test" theo nghĩa cũ (không còn tập test tách riêng —
mô hình cuối huấn luyện trên 100% dữ liệu). Thay vào đó so sánh **AUC
in-sample** (mô hình cuối dự đoán lại chính dữ liệu đã học — luôn lạc quan)
với **AUC Out-Of-Fold chính thức** (mỗi bệnh nhân được dự đoán bởi 1 fold
CHƯA từng thấy họ — trung thực). Gap lớn giữa 2 con số này là dấu hiệu
overfitting kinh điển, đáng tin cậy hơn cách so sánh cũ vì OOF dùng được
100% cỡ mẫu để đánh giá thay vì chỉ 20%. Rủi ro rò rỉ CỔ ĐIỂN (thống kê tập
test lọt vào bước tiền xử lý) được chặn BẰNG THIẾT KẾ dưới phương pháp mới
(preprocessor fit lại từ đầu trong từng fold — mục 3.1); kiểm tra Data
Leakage ở đây vì vậy chuyển sang kiểm tra TRÙNG LẶP BẢN GHI trong toàn bộ
dữ liệu (một rủi ro chất lượng dữ liệu khác).

| Bệnh (Track) | Mô hình | AUC in-sample | AUC Nested Outer OOF | Gap | Kết luận |
|---|---|---:|---:|---:|---|
| Tăng huyết áp — Kaggle (Full) | LightGBM | 0,7814 | 0,4990 | **+0,2824** | ⚠️ Overfitting rõ |
| Bệnh tim mạch (Full) | CatBoost | 0,8164 | 0,8014 | +0,0149 | ✅ Ổn |
| Bệnh tim mạch (Sàng lọc) | CatBoost | 0,8046 | 0,7905 | +0,0141 | ✅ Ổn |
| Đái tháo đường (Full) | CatBoost | 0,9849 | 0,9787 | +0,0062 | ✅ Ổn |
| Đái tháo đường (Sàng lọc) | CatBoost | 0,8483 | 0,8299 | +0,0184 | ✅ Ổn |
| Tăng huyết áp — NHANES (Full) | Logistic Regression | 0,7325 | 0,7288 | +0,0037 | ✅ Ổn |
| Tăng huyết áp — NHANES (Sàng lọc) | Logistic Regression | 0,7276 | 0,7241 | +0,0035 | ✅ Ổn |

**Phát hiện quan trọng cần nêu trung thực khi bảo vệ:**

1. **Hypertension Kaggle:** overfitting cực mạnh (Gap=+0,28) — mô hình
   LightGBM đủ linh hoạt để "học vẹt" các pattern nhiễu ngẫu nhiên trong dữ
   liệu dù nhãn không có tín hiệu thật. Đây là một bằng chứng độc lập khác
   (bên cạnh tương quan, MI, SHAP, Label Validity, Robustness — mục 4.8)
   cùng khẳng định một kết luận: dữ liệu này không có quan hệ thật giữa đặc
   trưng và
   nhãn.
2. **Hypertension NHANES — cải thiện đáng chú ý so với phiên bản trước:**
   dưới phương pháp 80/20 cũ, mô hình CatBoost được chọn cho bộ này overfit
   đáng kể (Gap cũ ≈ +0,22-0,22). Dưới phương pháp 5-Fold CV mới, **quy
   trình CV tự động chọn Logistic Regression** (mô hình tuyến tính đơn giản
   nhất trong 5 thuật toán) làm mô hình tốt nhất cho bộ NHANES — vì Logistic
   Regression có AUC Out-Of-Fold cao hơn CatBoost trên cỡ mẫu nhỏ này (mục
   3.7). Kết quả: Gap giảm từ +0,22 xuống chỉ còn **+0,0037** — gần như
   không còn overfitting. Đây là minh chứng cụ thể cho lợi ích của việc
   chuyển sang 5-Fold CV: quy trình lựa chọn mô hình dựa trên đánh giá trung
   thực hơn (OOF, dùng 100% dữ liệu) tự nhiên tránh được các mô hình phức
   tạp quá mức so với cỡ mẫu, mà không cần can thiệp thủ công.
3. **Cardio và Diabetes (cả 2 track):** Gap nhỏ (0,01-0,02) — không có dấu
   hiệu overfitting, đáng tin cậy để tham khảo trực tiếp.
4. **Duplicate Check (trùng lặp bản ghi trong toàn bộ dữ liệu):** không phát
   hiện rò rỉ tiền xử lý nào (được chặn bằng thiết kế — xem trên). Có trùng
   lặp TỔ HỢP ĐẶC TRƯNG giữa 2 người khác nhau ở một số trường hợp (Cardio
   ~1,5%, Diabetes Track Sàng lọc lên tới 25,5%) — đây là hiện tượng thống
   kê bình thường khi số đặc trưng ít/rời rạc và cỡ mẫu lớn (hai người có
   thể trùng tuổi/giới tính/BMI/tiền sử mà không phải cùng một bản ghi),
   **không phải rò rỉ dữ liệu theo nghĩa cổ điển**.

### 4.10. Decision Curve Analysis (DCA)

![Hình 4.10 — Decision Curve Analysis.](../images/dca_curves_v2.png)

*Hình 4.10 — Decision Curve Analysis.*

Bổ sung theo góp ý: Decision Curve Analysis (Vickers & Elkin, 2006) trả lời
câu hỏi lâm sàng thực tế mà ROC-AUC không trả lời được — "ở ngưỡng nguy cơ
nào thì DÙNG mô hình này thực sự tốt hơn 2 chiến lược cực đoan: can thiệp
cho tất cả mọi người (Treat All), hoặc không can thiệp cho ai cả (Treat
None)?" Net Benefit tại ngưỡng pt được tính:

```
NB_model = (TP/n) − (FP/n) × [pt / (1−pt)]
NB_all   = tỉ lệ dương tính − (1 − tỉ lệ dương tính) × [pt / (1−pt)]
NB_none  = 0
```

**Sửa lỗi phương pháp (đáng ghi nhận qua code review — Chương 8):** phiên
bản trước xác định "khoảng ngưỡng hữu ích" bằng cách lấy min/max của MỌI
điểm ngưỡng riêng lẻ mà mô hình có lợi ích ròng cao hơn — nhưng đường Net
Benefit có thể cắt qua lại NHIỀU LẦN (đặc biệt với mô hình phân biệt kém),
khiến khoảng [min, max] đó chứa nhiều điểm Ở GIỮA không thực sự hữu ích. Đề
tài đã kiểm tra lại và phát hiện điều này xảy ra ở CẢ 4 bộ dữ liệu; đã sửa
để tìm **đoạn ngưỡng LIÊN TỤC** thực sự hữu ích thay vì chỉ lấy min/max:

| Bệnh | Khoảng ngưỡng hữu ích LIÊN TỤC (đã sửa) | Khoảng cũ (có lỗi, có gaps) |
|---|---|---|
| Bệnh tim mạch | 5%–87% (rất rộng) | 2%–88% |
| Đái tháo đường | 1%–46% (rộng, nhưng có đoạn nhỏ tách rời ở 70-90%) | 1%–90% (gộp nhầm 2 đoạn làm 1) |
| Tăng huyết áp (NHANES) | 5%–53% | 1%–89% (sai đáng kể) |
| Tăng huyết áp (Kaggle) | **81%–83%** (rất hẹp, đứt quãng — xem cảnh báo dưới) | 72%–89% (phóng đại gấp ~8 lần độ rộng thật) |

**Cardio** vẫn cho khoảng ngưỡng hữu ích rất rộng ngay cả sau khi sửa —
nghĩa là mô hình mang lại lợi ích ròng cao hơn cả 2 chiến lược cực đoan ở
hầu hết mọi mức độ e ngại rủi ro của bác sĩ/người dùng, củng cố thêm giá trị
ứng dụng thực tiễn đã nêu ở Chương 7. **Diabetes** có thêm một đoạn hữu ích
nhỏ tách rời ở ngưỡng 70-90% (ít ý nghĩa thực tiễn vì ngưỡng quá cao), nhưng
đoạn chính (1-46%) đã bao phủ dải ngưỡng lâm sàng thường dùng nhất.

**⚠️ Diễn giải thận trọng cho Hypertension Kaggle:** sau khi sửa lỗi, khoảng
"hữu ích" thực sự LIÊN TỤC chỉ còn **81-83%** (2 điểm phần trăm, đứt quãng
với một điểm đơn lẻ khác ở 74%) — hẹp hơn nhiều so với con số 72-89% (có lỗi)
của phiên bản trước, và củng cố MẠNH HƠN NỮA kết luận rằng khoảng "hữu ích"
hiển thị ở bộ dữ liệu này **nhiều khả năng là ảo giác thống kê**, do tỉ lệ
dương tính trong dữ liệu rất cao (71,9%) — khi tỉ lệ mắc bệnh nền đã cao sẵn,
phép so sánh với "Treat All" có thể cho kết quả trông "hữu ích" dù mô hình
không hề có tín hiệu dự đoán thật (AUC≈0,4990, đã xác nhận qua tương quan,
Mutual Information, SHAP, Label Validity Check, Model Diagnostics, và
Robustness Analysis ở các mục trước). Đây là một ví dụ quan trọng cho thấy
**một kỹ thuật đánh giá đơn lẻ có thể gây hiểu lầm nếu tách rời khỏi bức
tranh tổng thể** — lý do đề tài luôn đối chiếu nhiều phương pháp độc lập
trước khi kết luận, thay vì dựa vào 1 chỉ số duy nhất.

---

## CHƯƠNG 5: DASHBOARD & ỨNG DỤNG THỰC TẾ

![Hình 5 — Health Score và tổng quan dữ liệu.](../images/dataset_health_score_v2.png)

*Hình 5 — Health Score và tổng quan dữ liệu.*

Hệ thống được đóng gói thành ứng dụng Streamlit (`app/main.py`), **11 trang**:

1. **Trang chủ** — giới thiệu kiến trúc, 3 bài toán, phát hiện quan trọng.
2. **Đánh giá chất lượng dữ liệu** — Dataset Health Report tự động (6 kiểm
   tra) cho cả 3 bệnh, bao gồm cảnh báo Label Validity trực tiếp trên giao
   diện khi phát hiện vấn đề.
3. **Dự đoán & Giải thích** — nhập hồ sơ bệnh nhân, nhận xác suất rủi ro qua
   **Risk Gauge**, badge **Conformal Prediction** (chắc chắn/không chắc
   chắn ở mức tin cậy đã chọn — Chương 9.1), SHAP waterfall cá thể, **What-if
   Analysis**, **Actionable Recourse** (đề xuất tính toán từ mô hình — Chương
   9.3), Top bệnh nhân tương tự, và nút tải Patient Report dạng PDF.
4. **Sàng lọc không xét nghiệm (Track A)** — dự đoán nguy cơ chỉ dùng tuổi,
   BMI, huyết áp và lối sống, không cần kết quả xét nghiệm máu (Chương 7).
5. **Bảng Nguy Cơ Chuyển Hóa Tổng Hợp** — Composite Cardiometabolic Risk
   Score (Chương 9.2): kết hợp 3 mô hình Track A thành 1 bảng nguy cơ đa
   bệnh cho 1 người, từ 1 bộ input duy nhất.
6. **Bệnh nhân tương tự** — khám phá Similarity Search độc lập.
7. **Phân tích đồng mắc** — kiểm định Chi-square + so sánh liên bệnh (3 bộ
   dữ liệu Kaggle gốc; NHANES là cohort đối chứng riêng, không đưa vào so
   sánh này để tránh trộn lẫn 2 mục đích khác nhau).
8. **So sánh mô hình** — bảng 5 thuật toán (đánh giá bằng 5-Fold CV, Out-Of-
   Fold), ma trận nhầm lẫn, SHAP toàn cục, và **Model Card đầy đủ** (chuẩn
   "Model Cards for Model Reporting", Mitchell et al. 2019) cho mỗi bệnh.
9. **Đánh giá chuyên sâu** — Calibration, Error Analysis (có diễn giải y
   khoa), McNemar, DeLong, PR Curve, **Bootstrap CI** (AUC/Brier/F1),
   **Conformal Prediction**, SHAP Interaction, 5-Fold CV chi tiết, Ablation,
   Fairness + **Fairness Mitigation** (Nested CV), Robustness, Model
   Diagnostics, DCA, Benchmark (toàn bộ Chương 4 và 9.1 ở dạng tương tác).
10. **Deep Learning & Embedding** — kiến trúc AutoEncoder, loss curve, không
    gian embedding trực quan hoá có thể chọn **PCA / t-SNE / UMAP**.
11. **Thông tin đề tài** — tóm tắt phương pháp luận, tài liệu tham khảo.

Recommendation Engine (rule-based, có trọng số theo mức độ rủi ro và giá trị
lâm sàng từng chỉ số) luôn kèm khuyến cáo "chỉ mang tính tham khảo, không
thay thế chẩn đoán của bác sĩ" — chủ động xử lý rủi ro đạo đức đã lường
trước trong đề cương.

---

## CHƯƠNG 6: HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN

### 6.1. Hạn chế đã biết

* Bộ dữ liệu Tăng huyết áp (Kaggle) không mang tín hiệu dự đoán thật (Chương
  3.5, 4.5) — đã được đối chứng trực tiếp bằng NHANES-derived ở mục 3.7.
* Ba bộ dữ liệu (Hypertension/Cardio/Diabetes) là 3 cohort độc lập — phân
  tích đồng mắc liên bệnh ở mức B (mục 3.4) là so sánh xu hướng quần thể,
  không phải ghép nối bệnh nhân thật.
* AutoEncoder cài đặt bằng MLPRegressor thay vì PyTorch do giới hạn hạ tầng
  phát triển (không ảnh hưởng đến tính đúng đắn về mặt kiến trúc/khái niệm).
* Recommendation Engine là rule-based, không phải hệ chẩn đoán y khoa được
  kiểm chứng lâm sàng.
* Incremental/Staged Ablation đã được lặp lại qua 5 seed của Stratified 5-Fold CV
  (Repeated K-Fold) cho Cardio/Diabetes/Hypertension-NHANES (mục 4.4). Riêng
  bộ Hypertension Kaggle không lặp đa seed vì đã có đủ nhiều bằng chứng độc
  lập (tương quan, MI, SHAP, Label Validity, Model Diagnostics, Robustness,
  đồng mắc NHANES — Chương 3-4) khẳng định dữ liệu vô nghĩa.
* Bộ NHANES cho Demographic Parity Difference ~19,6% giữa Nam/Nữ (mục 4.6) —
  đã điều tra thêm ở mục 4.6/4.7: tỉ lệ THẬT chỉ chênh 9,6 điểm %, nhưng mô
  hình dự đoán chênh tới 19,6 điểm % — mô hình khuếch đại chênh lệch thật gần
  gấp đôi, không chỉ phản ánh dịch tễ. Đã thử nghiệm giải pháp Fairness
  Mitigation (mục 4.7) nhưng chỉ ở mức proof-of-concept (ngưỡng hiệu chỉnh
  trên cùng tập dữ liệu Out-Of-Fold).
* Robustness mới kiểm tra bằng mô phỏng nhiễu Gauss (perturbation test), CHƯA
  phải giám sát Data Drift thật trên dữ liệu production theo thời gian.
* Fairness Mitigation (mục 4.7), Robustness Analysis (mục 4.8) và Decision
  Curve Analysis (mục 4.10) đều dùng lại mô hình triển khai cuối cùng (huấn
  luyện trên 100% dữ liệu) — một số con số "0% nhiễu"/"in-sample" trong các
  mục này có thể lạc quan hơn một chút so với AUC Out-Of-Fold chính thức;
  phần đáng tin cậy nhất để đọc là ĐỘ THAY ĐỔI tương đối, không phải giá trị
  tuyệt đối (đã chú thích rõ ở từng mục liên quan).

### 6.2. Hướng phát triển tiếp theo

* ✅ ~~Thay thế/bổ sung bộ dữ liệu Tăng huyết áp bằng dữ liệu NHANES-derived~~
  — đã hoàn thành bằng NHANES (CDC), xem mục 3.7. Kết quả: Label Validity
  Check chuyển từ Fail (Cohen's d<0,01) sang Pass (Cohen's d=2,05), AUC tăng
  từ 0,4990 lên 0,7288 dù không dùng huyết áp làm đầu vào — ủng hộ giả thuyết
  rằng bộ dữ liệu Kaggle cụ thể có vấn đề về tính hợp lệ của nhãn; đây chưa
  phải xác nhận lâm sàng cuối cùng.
* ✅ ~~Tìm hiểu sâu hơn nguyên nhân chênh lệch Demographic Parity ~20%~~ —
  đã hoàn thành (mục 4.6/4.7): mô hình khuếch đại chênh lệch dịch tễ thật
  gần gấp đôi; đã thử nghiệm Fairness Mitigation bằng ngưỡng riêng theo nhóm.
* ✅ ~~Lặp lại Incremental/Staged Ablation qua nhiều seed~~ — đã hoàn thành cho 3/4 bệnh
  (mục 4.4), xác nhận kết quả cực kỳ ổn định (std ≤0,0008 mọi giai đoạn).
* ✅ ~~Thay chia train/test 80/20 bằng phương pháp đánh giá nghiêm ngặt hơn~~
  — đã hoàn thành: toàn bộ đề tài chuyển sang Stratified 5-Fold Cross-
  Validation (Out-Of-Fold), dùng được 100% cỡ mẫu để đánh giá thay vì chỉ
  20%, đồng thời tự động khắc phục vấn đề overfitting từng ghi nhận ở mô
  hình NHANES (CV chọn Logistic Regression thay vì CatBoost quá phức tạp so
  với cỡ mẫu — xem mục 4.9).
* ✅ ~~Bổ sung DeLong Test, Precision-Recall Curve, SHAP Interaction~~ — đã
  hoàn thành (mục 4.3b-4.3d); phát hiện thêm một trường hợp McNemar và
  DeLong bất đồng kết luận ở Cardio (mục 4.3b), có giá trị phương pháp luận.
* Áp dụng Fairness Mitigation với tập validation độc lập (thay vì cùng tập
  dữ liệu Out-Of-Fold) — cần thêm dữ liệu hoặc kỹ thuật nested cross-
  validation.
* Data Drift Detection thật (cần dữ liệu theo mốc thời gian) và Adaptive
  Retraining tự động.
* Nâng cấp AutoEncoder lên PyTorch/TabTransformer khi có hạ tầng phù hợp.
* Kiểm chứng lại hệ thống với dữ liệu bệnh viện Việt Nam thật.
* Bổ sung Embedding Visualization (t-SNE/UMAP), Patient Report dạng PDF, và
  Model Card (JSON/markdown) chuẩn hoá cho từng mô hình — đã lên kế hoạch,
  chưa triển khai do giới hạn thời gian.

---

## CHƯƠNG 7: HƯỚNG ỨNG DỤNG THỰC TIỄN — SÀNG LỌC KHÔNG CẦN XÉT NGHIỆM

### 7.1. Động lực

Ba mô hình ở các chương trước (Cardio, Diabetes, Hypertension-NHANES) đều
dùng ít nhất 1-2 đặc trưng cần **xét nghiệm máu** (cholesterol, glucose,
HbA1c). Đây là rào cản triển khai thực tế: không phải trạm y tế xã, trường
học, hay người dân tự sàng lọc tại nhà đều tiếp cận được xét nghiệm máu. Đề
tài bổ sung **Track A (Sàng lọc)** — huấn luyện lại toàn bộ 5 mô hình cho mỗi
bệnh, loại bỏ hoàn toàn đặc trưng cần xét nghiệm máu, chỉ giữ dữ liệu tự đo
(tuổi, BMI, huyết áp đo bằng máy đo tại nhà) và tự khai (lối sống, tiền sử) —
song song với **Track B (Đầy đủ)** đã có.

### 7.2. Kết quả

| Bệnh | Đặc trưng bị loại (cần xét nghiệm) | AUC Track B (đầy đủ) | AUC Track A (sàng lọc) | Chênh lệch |
|---|---|---:|---:|---:|
| Bệnh tim mạch | cholesterol, gluc | 0,8014 | 0,7905 | **-0,0109** |
| Tăng huyết áp (NHANES) | TotChol, DirectChol | 0,7288 | 0,7241 | **-0,0047** |
| Đái tháo đường | HbA1c_level, blood_glucose_level | 0,9787 | 0,8299 | -0,1488 |

### 7.3. Diễn giải

**Cardio và Hypertension:** chênh lệch AUC chỉ ~0,005-0,01 — gần như không
mất gì khi bỏ xét nghiệm máu. Điều này hợp lý về mặt y khoa: nguy cơ tim
mạch và tăng huyết áp phần lớn được giải thích bởi tuổi, BMI, huyết áp, hút
thuốc — những yếu tố đo được không cần xét nghiệm. **Kết luận thận trọng:
Track A có tiềm năng làm bước sàng lọc sơ bộ trong các cohort này**, nhưng
chưa phải bằng chứng triển khai lâm sàng độc lập vì chưa có prospective
validation hoặc đánh giá tác động lên quyết định điều trị.

**Đái tháo đường:** chênh lệch lớn (~0,15) vì HbA1c và glucose máu gần như
**định nghĩa** ra chẩn đoán đái tháo đường (tiêu chuẩn ADA dựa trực tiếp trên
2 chỉ số này) — mất chúng tương đương mất phần lớn thông tin chẩn đoán. Track
Track A cho Diabetes (AUC 0,8299) có tín hiệu sàng lọc sơ bộ trong cohort này,
nhưng chưa được xác nhận ngoài dữ liệu và không thể thay thế xét nghiệm —
cần nêu rõ giới hạn này khi trình bày, không phóng đại khả năng của Track A.

### 7.4. Mô hình ứng dụng đề xuất

```
Người dân / Trạm y tế xã
        │
        ▼
Track A (Sàng lọc — tuổi, BMI, huyết áp, lối sống)
        │
        ├── Nguy cơ THẤP → theo dõi định kỳ, không cần xét nghiệm ngay
        │
        └── Nguy cơ TRUNG BÌNH/CAO → khuyến nghị đi xét nghiệm máu
                    │
                    ▼
            Track B (Đầy đủ — có kết quả xét nghiệm) → đánh giá chính xác hơn
```

Mô hình phân tầng này (tiered screening) đúng tinh thần khuyến nghị của WHO
về sàng lọc bệnh không lây tại cộng đồng: dùng công cụ chi phí thấp để lọc
trước, chỉ dùng xét nghiệm (chi phí cao hơn) cho nhóm thực sự cần.

---

## CHƯƠNG 8: KIỂM CHỨNG CHẤT LƯỢNG MÃ NGUỒN (CODE REVIEW)

Để đảm bảo các con số trong Chương 3-4 phản ánh đúng thực tế (không bị lỗi
kỹ thuật làm sai lệch), toàn bộ mã nguồn được rà soát thủ công (không chỉ
chạy kiểm thử tự động) qua **3 đợt** — đợt đầu trước khi chuyển đổi phương
pháp đánh giá, đợt hai ngay sau khi hoàn tất chuyển sang Stratified 5-Fold CV
(mục 8.3), và đợt ba khi chạy lại toàn bộ 8 notebook để xác nhận không còn
sót lỗi (mục 8.6). Tổng cộng phát hiện và đã sửa **4 lỗi ảnh hưởng trực
tiếp đến số liệu hoặc hiển thị đã công bố**, cùng nhiều vấn đề chất lượng mã
nguồn khác.

### 8.1. Lỗi đã sửa — ảnh hưởng đến số liệu

**Lỗi 1 — So khớp sai tên biến hạng mục sau one-hot encoding.** Hàm kiểm tra
Feature Importance Consistency (mục 2.4) so khớp tên biến định nghĩa dạng
hạng mục (vd. `cholesterol` ở Cardio) bằng chuỗi chính xác, nhưng sau one-hot
encoding, tên thực tế là `cholesterol_1`, `cholesterol_2`, `cholesterol_3` —
không bao giờ khớp. Hệ quả: **Cardio bị đánh giá sai là Warning (95/100)**
trong khi thực tế `cholesterol_1` (MI=0,023) và `cholesterol_3` (MI=0,025)
đều nằm trong Top-8 thật. Sau khi sửa, **Cardio đạt Pass tuyệt đối
(100/100)**. Đây là ví dụ cụ thể cho thấy một lỗi kỹ thuật nhỏ có thể dẫn
đến kết luận sai trong báo cáo nếu không được rà soát kỹ.

**Lỗi 2 — Recommendation Engine khẳng định lâm sàng dựa trên dữ liệu không
tồn tại.** Ở mô-đun Track A (Sàng lọc), điều kiện gốc của Cardio là
`if cholesterol >= 2 or xác_suất >= 0.7` — nghĩa là nếu xác suất dự đoán cao,
hệ thống sẽ khẳng định "cholesterol ở mức cao" **kể cả khi Track A không hề
thu thập dữ liệu cholesterol**. Đây là lỗi nghiêm trọng hơn một lỗi tính
toán thông thường vì tạo ra một tuyên bố lâm sàng cụ thể không có căn cứ dữ
liệu. Đã sửa: mọi khuyến nghị liên quan xét nghiệm máu (cholesterol, glucose,
HbA1c) chỉ được đưa ra khi dữ liệu đó THỰC SỰ có trong input.

### 8.2. Vấn đề chất lượng mã nguồn khác (đã sửa, không ảnh hưởng số liệu)

| Vấn đề | Mô tả |
|---|---|
| Code chết trong `clean()` | Một biểu thức if/else có 2 nhánh giống hệt nhau (không ảnh hưởng kết quả, chỉ dư thừa) |
| Đường dẫn tương đối | Khối `__main__` của `data_pipeline.py` dùng đường dẫn tương đối thay vì hằng số tuyệt đối, có thể ghi nhầm thư mục nếu chạy từ vị trí khác |
| Docstring lỗi thời | Mô tả đầu file `advanced_evaluation.py` vẫn ghi "5 nội dung" trong khi file đã mở rộng lên 9 |
| Ablation Study dùng nhầm đặc trưng xét nghiệm | Baseline của Ablation Study (Diabetes, Hypertension-NHANES) vô tình chọn phải đặc trưng cần xét nghiệm máu, mâu thuẫn với thông điệp Track A/B ở Chương 7 |
| Leakage Risk bỏ sót đặc trưng hạng mục | Chỉ quét `numeric_features`, không quét `categorical_features` — đã mở rộng quét cả 2 |
| `comorbidity.py` hard-code | Hàm `within_dataset_comorbidity()` viết tay từng cặp cột thay vì generic hoá qua config — giữ nguyên có chủ đích (mỗi cặp là 1 quan hệ lâm sàng cụ thể cần hiểu biết chuyên môn để xác định), đã bổ sung thêm 1 kiểm định cho NHANES |

### 8.3. Đợt rà soát bổ sung — sau khi chuyển sang Stratified 5-Fold CV

Sau khi toàn bộ pipeline được viết lại để chuyển từ chia train/test 80/20
sang Stratified 5-Fold Cross-Validation (Out-Of-Fold — mục 3.1), một đợt rà
soát thủ công thứ hai được thực hiện để tìm lỗi có thể phát sinh trong quá
trình refactor quy mô lớn này. Phát hiện thêm **1 lỗi ảnh hưởng trực tiếp
đến số liệu đã công bố** (nghiêm trọng hơn cả 2 lỗi ở mục 8.1) và một số vấn
đề chất lượng mã nguồn khác.

**Lỗi 3 (nghiêm trọng nhất đề tài) — Decision Curve Analysis lấy nhầm
min/max thay vì đoạn liên tục.** Hàm tính "khoảng ngưỡng mô hình có lợi ích
lâm sàng" (mục 4.10) xác định khoảng hữu ích bằng cách lấy giá trị nhỏ nhất
và lớn nhất của MỌI điểm ngưỡng riêng lẻ thoả điều kiện — nhưng đường Net
Benefit có thể cắt qua lại đường tham chiếu NHIỀU LẦN (đặc biệt với mô hình
phân biệt kém), khiến khoảng [min, max] đó chứa các điểm Ở GIỮA không thực
sự thoả điều kiện. Kiểm tra lại phát hiện điều này xảy ra ở **cả 4/4 bộ dữ
liệu**, nghiêm trọng nhất ở Tăng huyết áp (Kaggle): khoảng công bố ban đầu
"72-89%" (rộng 17 điểm %) thực chất có tới 6/10 điểm ở giữa KHÔNG thoả điều
kiện — đoạn liên tục thực sự chỉ rộng **2 điểm % (81-83%)**, phóng đại gấp
gần 9 lần. Đã viết lại thuật toán để tìm đúng đoạn ngưỡng liên tục (xem bảng
đối chiếu ở mục 4.10). Đây là lỗi có khả năng gây hiểu lầm cao nhất trong
toàn bộ đề tài nếu không được phát hiện, vì con số "72-89%" trông hợp lý và
không có gì bất thường khi đọc thoáng qua.

**Các vấn đề khác đã sửa trong đợt này:**

| Vấn đề | Mô tả |
|---|---|
| Hàm `evaluate()` chết và hỏng | Hàm cũ trong `train_models.py` không còn được gọi ở đâu sau refactor, nhưng vẫn tồn tại và sẽ crash (`NameError`) nếu ai đó gọi lại, vì các import nó cần đã bị xoá cùng lúc — đã xoá hẳn hàm này |
| SHAP Interaction lấy mẫu thiên lệch | Lấy "sample_size dòng ĐẦU TIÊN" thay vì mẫu ngẫu nhiên — dữ liệu gốc có thể có cấu trúc thứ tự tiềm ẩn; đã đo thực nghiệm thấy chênh lệch tỉ lệ nhãn tới 3,6 điểm % (Hypertension) so với toàn bộ dữ liệu. Đã sửa dùng `np.random.RandomState` để lấy mẫu ngẫu nhiên có `random_state` cố định (tái lập được) |
| Comment/docstring bị lặp đôi | 3 vị trí (`train_screening_models.py` module docstring, 2 block comment trong `advanced_evaluation.py`) bị lặp do thao tác chỉnh sửa trước đó — không ảnh hưởng logic nhưng gây khó đọc code khi chấm điểm |
| Ghi chú lỗi thời với số liệu cứng | Comment ở `fairness_mitigation_group_threshold` còn ghi cứng "cỡ mẫu nhỏ (4.177 dòng)" — số này chỉ đúng cho riêng NHANES, sai/gây nhầm lẫn khi hàm chạy cho 3 bộ dữ liệu còn lại; đã viết lại thành ghi chú tổng quát |
| Tiêu đề mục bị đảo thứ tự | Mục 3.6 (phát hiện phụ Diabetes) từng nằm SAU mục 3.7 (Independent Dataset Evaluation) trong văn bản dù đánh số trước — đã sắp xếp lại đúng thứ tự vật lý khớp số thứ tự |

### 8.5. Quy trình kiểm chứng sau khi sửa (đợt 2)

Toàn bộ pipeline được chạy lại (`train_models.py`, `train_screening_models.py`,
`advanced_evaluation.py`, `model_diagnostics.py`, `run_ablation_multiseed.py`)
và đối chiếu với **120 test tự động ở vòng xác minh lịch sử** (tăng từ 72 lên 87, bổ sung
`tests/test_cv_utils.py` — 14 test khoá riêng hành vi của phương pháp 5-Fold
CV: mọi dòng dữ liệu có đúng 1 dự đoán out-of-fold, các thuật toán trong cùng
1 lượt so sánh dùng chung đúng 1 cách chia fold — điều kiện bắt buộc để
McNemar/DeLong hợp lệ, và preprocessor được fit lại đúng số lần bằng số fold
chứ không dùng lại thống kê toàn cục). Toàn bộ Dashboard cũng được kiểm thử
bằng một smoke test riêng mô phỏng đúng luồng dữ liệu của cả 10 trang cho cả
4 bộ dữ liệu trước khi đóng gói bản cập nhật.

### 8.6. Đợt rà soát thứ ba — chạy lại và kiểm tra toàn bộ 8 notebook

Đợt rà soát ở mục 8.3-8.5 chỉ trực tiếp chạy lại 3/8 notebook (04, 06, 08 —
những notebook liên quan huấn luyện/đánh giá mô hình). 5 notebook còn lại
(01, 02, 03, 05, 07) chưa được xác nhận có còn chạy đúng dưới phương pháp
5-Fold CV mới hay không — bản thân báo cáo trước đó cũng nêu rõ đây là rủi ro
còn tồn đọng. Đợt rà soát này chạy lại và kiểm tra thủ công toàn bộ 8/8
notebook, phát hiện thêm:

**Lỗi 4 — ảnh hưởng cả Dashboard đang chạy (không chỉ notebook).** Hàm dùng
chung `build_unified_population_table()` và `cross_dataset_shared_features()`
trong `comorbidity.py` lặp qua toàn bộ `DISEASE_CONFIGS` — sau khi bộ NHANES
được thêm vào hệ thống (nay có 4 bệnh thay vì 3), hai hàm này vô tình kéo
NHANES vào bảng so sánh "3 bộ dữ liệu Kaggle gốc" dù NHANES không có cột
`shared_glucose` tương ứng, khiến **trang "Phân Tích Đồng Mắc" trên Dashboard
hiển thị một cột glucose rỗng 100% cho NHANES** mà không có cảnh báo nào.
Đã sửa loại trừ NHANES khỏi 2 hàm này một cách tường minh (NHANES là cohort
đối chứng bên ngoài phục vụ mục đích khác — Independent Dataset Evaluation, không phải
1 trong 3 bài toán được so sánh đồng mắc), tái tạo lại dữ liệu cho Dashboard,
và bổ sung 3 test hồi quy khoá riêng hành vi này.

**Lỗi lặp lại nhiều lần — biểu đồ âm thầm bỏ sót NHANES:** cùng loại lỗi đã
phát hiện ở Notebook 04/06 (mục 8.3) — `plt.subplots(1, 3, ...)` cố định kết
hợp `zip()` với vòng lặp qua `DISEASE_CONFIGS` (nay 4 bệnh) — lặp lại ở
Notebook 03 (biểu đồ Mutual Information) và Notebook 05 (2 biểu đồ AutoEncoder
Loss Curve và không gian Embedding). Nghiêm trọng nhất là **Notebook 07**, nơi
lỗi này ảnh hưởng trực tiếp đến biểu đồ **Label Validity Check** — chính là
kiểm tra trung tâm nhất của toàn bộ luận điểm Independent Dataset Evaluation trong đề
tài. Với mỗi trường hợp, đã cân nhắc riêng: Notebook 01 và 03 (phạm vi vốn
dành riêng cho 3 bộ dữ liệu Kaggle theo đúng tiêu đề mục) được sửa để loại
trừ NHANES một cách tường minh; Notebook 05 và 07 (nội dung không giới hạn ở
"3 bệnh") được sửa để MỞ RỘNG hiển thị đủ cả 4 bộ dữ liệu — đặc biệt ở
Notebook 07, đã bổ sung hẳn một đoạn diễn giải đối chứng trực tiếp: Label
Validity Check cho kết quả ❌ Fail ở Hypertension Kaggle nhưng ✅ Pass ở
NHANES (Cohen's d = 2,05) — đúng bằng chứng cốt lõi của Chương 3.7.

**Lỗi thực thi (sẽ crash nếu chạy lại):** Notebook 01 in thông báo "Đã lưu 3
file" bằng số cứng dù vòng lặp thực tế chạy qua 4 bệnh (sẽ lưu nhầm 4 file
nhưng báo sai số) — đã sửa dùng biến đếm động. Notebook 07 gặp `KeyError` vì
thiếu xử lý trạng thái "ℹ️ N/A" (một kiểm tra không áp dụng được cho NHANES)
trong từ điển icon vốn chỉ tính đến 3 trạng thái Pass/Warning/Fail của 3 bộ
dữ liệu Kaggle gốc — đã bổ sung.

Sau khi sửa, toàn bộ **8/8 notebook (144 cell) chạy lại thành công, 0 lỗi**,
và test suite từng tăng lên **97 test** (vòng xác minh lịch sử; thêm `tests/test_comorbidity.py` — 3 test
khoá hành vi loại trừ NHANES khỏi 2 hàm so sánh liên bệnh).

### 8.7. Đợt rà soát thứ tư — Nested Cross-Validation cho quy trình CHỌN mô hình

Đợt rà soát ở mục 8.3-8.6 đã chuyển việc ƯỚC LƯỢNG hiệu năng sang Out-Of-Fold
(mọi bệnh nhân được dự đoán đúng 1 lần bởi mô hình chưa từng thấy họ). Tuy
nhiên, một kiểm tra sau đó phát hiện: bước CHỌN thuật toán (trong 5 thuật
toán) vẫn dùng CHÍNH con số Out-Of-Fold sẽ được báo cáo làm tiêu chí chọn
("chọn best-of-5 hậu nghiệm") — tức là con số "chính thức" trong toàn bộ
Chương 3-4 mang một thiên lệch lạc quan nhỏ nhưng có thật: chọn thuật toán
tốt nhất trong 5 ước lượng CV rồi báo cáo đúng ước lượng đó luôn lạc quan
hơn một ước lượng độc lập với bước chọn. Đây là loại thiên lệch kinh điển mà
**Nested Cross-Validation** (Varma & Simon, 2006) được thiết kế để loại bỏ.

**Đã sửa:** viết lại toàn bộ pipeline đánh giá (`cv_utils.py`,
`train_models.py`, `train_screening_models.py`, `advanced_evaluation.py`,
`model_diagnostics.py`, `model_card.py`, Dashboard) theo đúng thiết kế
Nested CV: với mỗi outer fold (5 fold), thuật toán được CHỌN bằng inner CV
(3 fold) chỉ trên phần train của outer fold đó — chưa từng thấy outer test
— sau đó refit và dự đoán trên outer test. Lặp lại cho cả 5 outer fold, gộp
lại thành "Nested Outer OOF" — con số CHÍNH THỨC mới, thay thế hoàn toàn con
số Out-Of-Fold đơn thuần trước đó ở mọi nơi báo cáo hiệu năng hệ thống. Mô
hình triển khai cuối cùng (dùng trên Dashboard) vẫn được chọn bằng 1 vòng CV
riêng trên 100% dữ liệu — nhưng con số ĐÓ nay được ghi rõ
`is_official_performance: false` trong metadata, không còn bị nhầm là ước
lượng hiệu năng chính thức.

**Kết quả sau khi rerun toàn bộ (cả Track A và Track B, cả 4 bộ dữ liệu):**

| Bệnh | Thuật toán thắng mỗi outer fold | AUC Out-Of-Fold cũ | AUC Nested Outer OOF mới | Thay đổi |
|---|---|---:|---:|---:|
| Tăng huyết áp (Kaggle) | RandomForest, CatBoost×4 (KHÔNG ổn định) | 0,4993 | 0,4990 | -0,0003 |
| Bệnh tim mạch | CatBoost (cả 5/5 fold) | 0,8014 | 0,8014 | 0,0000 |
| Đái tháo đường | CatBoost (cả 5/5 fold) | 0,9787 | 0,9787 | 0,0000 |
| Tăng huyết áp (NHANES) | Logistic Regression (cả 5/5 fold) | 0,7288 | 0,7288 | 0,0000 |

**Diễn giải quan trọng:** ở Bệnh tim mạch và Đái tháo đường, CatBoost thắng
áp đảo ở CẢ 5/5 outer fold nên số Nested trùng khít với số cũ — đúng lý
thuyết: khi có 1 thuật toán vượt trội rõ ràng, quy trình chọn mô hình không
có gì để "hậu nghiệm hoá", nên Nested hay không Nested đều cho cùng kết quả.
Ngược lại, ở Tăng huyết áp (Kaggle) — bộ dữ liệu đã biết là không có tín hiệu
thật (mục 3.5-3.7) — thuật toán "thắng" thực sự ĐỔI giữa các outer fold
(RandomForest ở fold đầu, CatBoost ở 4 fold sau) dù chênh lệch AUC giữa
chúng gần như bằng 0. Đây CHÍNH XÁC là chữ ký (signature) của việc thiếu
Nested CV gây rủi ro: khi không có thuật toán nào thực sự tốt hơn, "thuật
toán thắng" chỉ là nhiễu thống kê, và số liệu thay đổi rất nhỏ (0,4993 →
0,4990) chỉ vì trường hợp này tình cờ không có tín hiệu để việc chọn mô hình
gây lệch lạc đáng kể — với một bộ dữ liệu có tín hiệu yếu nhưng không bằng 0,
độ lệch có thể lớn hơn. Do đó việc sửa lỗi này có giá trị về mặt PHƯƠNG PHÁP
LUẬN (loại bỏ đúng một nguồn thiên lệch đã biết) nhiều hơn là về mặt thay
đổi con số trong trường hợp cụ thể của đề tài.

Toàn bộ 125 test tự động (bổ sung 5 test khoá riêng hành vi Nested CV, trong
đó có 1 test bạch hộp ghi lại chính xác những dòng dữ liệu nào được dùng để
huấn luyện trong mỗi outer fold, đối chiếu với outer-test-fold để đảm bảo
không rò rỉ) đều pass sau khi rerun toàn bộ pipeline.

---

## CHƯƠNG 9: BA Ý TƯỞNG MỞ RỘNG (Conformal Prediction, Composite Risk Score, Actionable Recourse)

Sau khi hoàn thiện phương pháp đánh giá (Chương 3-4) và kiểm chứng chất
lượng mã nguồn (Chương 8), đề tài bổ sung 3 ý tưởng nhằm nâng tính mới và
tính ứng dụng — không chỉ đo lường mô hình kỹ hơn, mà tạo ra 3 SẢN PHẨM/
KHÁI NIỆM mới chưa có trong bản trước.

### 9.1. OOF/CV-based Conformal Prediction — tập dự đoán nhắm tới độ phủ mục tiêu

![Hình 9.1 — Hình tham chiếu calibration cho phần Conformal Prediction.](../images/calibration_curves_v2.png)

*Hình 9.1 — Hình tham chiếu calibration cho phần Conformal Prediction.*

**Động lực:** Calibration Curve (mục 4.1) chỉ đánh giá độ tin cậy TRUNG BÌNH
trên toàn bộ dữ liệu ("nói chung, khi mô hình báo 72% thì đúng ~72% trường
hợp"), không cho ước lượng gì về TỪNG bệnh nhân cụ thể. Conformal Prediction
(Vovk, Gammerman & Shafer, 2005) khắc phục điều này bằng cách sinh TẬP DỰ
ĐOÁN nhắm tới một mức ĐỘ PHỦ MỤC TIÊU 1-α đã chọn: tập dự đoán được kỳ vọng
chứa đúng nhãn thật với xác suất xấp xỉ 1-α.

**Cài đặt:** lấy cảm hứng từ Split Conformal Prediction cho phân loại nhị
phân (theo Sadinle, Lei & Wasserman, 2019), nhưng dùng THẲNG xác suất
Out-Of-Fold GỘP từ 5 fold (mục 3.1) làm "tập hiệu chỉnh" — tức là được sinh
ra bởi 5 MÔ HÌNH KHÁC NHAU (một mô hình mỗi fold), KHÔNG phải một mô hình cố
định duy nhất như Split Conformal kinh điển yêu cầu. **Lưu ý phương pháp
luận quan trọng:** vì vậy đây là một biến thể XẤP XỈ — "OOF/CV-based
conformal prediction" — KHÔNG mang đảm bảo độ phủ thống kê hình thức
(distribution-free guarantee) đã được chứng minh như Split Conformal kinh
điển; độ phủ ở đây được KIỂM CHỨNG THỰC NGHIỆM (xem bảng dưới), không suy ra
từ một định lý. Điểm phi tuân thủ (nonconformity score) cho nhãn thật y tại
xác suất dự đoán p: s=1-p nếu y=1, s=p nếu y=0. Ngưỡng q̂ là phân vị hiệu
chỉnh hữu hạn mẫu ⌈(n+1)(1-α)⌉/n của các s trên toàn bộ OOF.

**Kết quả (α=0,10, mức tin cậy mục tiêu 90%):**

| Bệnh | q̂ | % ca "không chắc chắn" | Độ phủ thực nghiệm |
|---|---:|---:|---:|
| Tăng huyết áp (Kaggle) | 0,5405 | **75,3%** | 90,0% |
| Bệnh tim mạch | 0,7229 | 42,7% | 90,0% |
| Đái tháo đường | 0,4733 | 0,0%* | 90,0% |
| Tăng huyết áp (NHANES) | 0,6941 | 56,6% | 90,1% |

*Ở Đái tháo đường, q̂<0,5 (do mô hình phân biệt rất tốt) khiến một số ca
(1,7%) ở đúng vùng xác suất quanh 0,5 rơi vào tập RỖNG {} thay vì {0,1} —
một loại kết quả RIÊNG, KHÔNG được gộp vào "không chắc chắn" hay "âm tính".
Đây là hiện tượng đã biết của phương pháp (chính bài báo gốc Sadinle et al.
2019 đã mô tả), nghĩa là "khác thường so với MỌI ca hiệu chỉnh ở CẢ HAI giả
thuyết", một dạng không chắc chắn khác về bản chất so với {0,1}, không phải
lỗi cài đặt.

**Phát hiện quan trọng — bằng chứng độc lập thêm cho luận điểm xuyên suốt:**
độ phủ thực nghiệm khớp gần như tuyệt đối với mức mục tiêu 90% ở cả 4 bệnh
(chênh lệch ≤0,1 điểm %) — đây là một kết quả đo được TRÊN chính dữ liệu
này, không phải một đảm bảo lý thuyết hình thức đã chứng minh (xem lưu ý
phương pháp luận ở trên). Đáng chú ý nhất: **75,3% bệnh nhân ở bộ
Hypertension Kaggle rơi vào vùng "không chắc chắn"**, so với **0% ở Đái
tháo đường** — một minh chứng định lượng, độc lập hoàn toàn với
AUC/Calibration/SHAP đã dùng trước đó, cho thấy mô hình Hypertension gần
như không bao giờ đủ tự tin để kết luận dứt khoát, đúng với kết luận "không
có tín hiệu thật" đã lặp lại xuyên suốt đề tài.

**Ứng dụng trên Dashboard:** mỗi lần dự đoán hiển thị badge "🎯 Conformal
Prediction (OOF/CV-based)" — báo rõ kết quả có đủ tin cậy để kết luận dứt
khoát hay cần đối chiếu thêm xét nghiệm/thăm khám, thay vì chỉ đưa ra 1 con
số xác suất mà không nói gì về độ tin cậy của chính con số đó.

### 9.2. Composite Cardiometabolic Risk Score — Bảng nguy cơ chuyển hóa tổng hợp

**Động lực:** ba mô hình hiện tại dự đoán độc lập dù chính Phân tích đồng
mắc (mục 3.4) đã xác nhận Tăng huyết áp và Đái tháo đường đồng mắc có ý
nghĩa thống kê cao trên dữ liệu NHANES-derived (χ²=59,49, p≈0) — khớp khái
niệm Hội chứng chuyển hóa (Metabolic Syndrome) trong y văn. Ý tưởng: biến
phát hiện đó thành một SẢN PHẨM cụ thể thay vì chỉ một bảng thống kê.

**Thiết kế và lưu ý phương pháp luận quan trọng:** đây KHÔNG phải một mô
hình đa đầu ra (multi-output) huấn luyện chung trên dữ liệu có liên kết
bệnh nhân — Cardio, Diabetes, và NHANES là 3 cohort hoàn toàn độc lập (đã
nêu ở Chương 6, không có bệnh nhân nào xuất hiện ở cả 3 bộ). Composite Score
chạy CÙNG MỘT người dùng Dashboard qua CẢ 3 mô hình Track A (sàng lọc,
không xét nghiệm — Chương 7) từ MỘT bộ input duy nhất, rồi tổng hợp 3 xác
suất đầu ra — hợp lệ về phương pháp vì không trộn dữ liệu giữa các cohort,
chỉ đơn giản là 3 lượt suy luận (inference) độc lập trên cùng 1 người thật.

**Cách tổng hợp:** báo cáo cả 3 xác suất riêng lẻ, một cờ định tính (đếm số
bệnh ở mức "Cao" — "🔴 Nguy cơ Hội chứng chuyển hóa CAO" nếu ≥2 bệnh Cao),
và MỘT xác suất "có ít nhất 1 trong 3 bệnh" tính theo giả định độc lập có
điều kiện đơn giản hoá (1-∏(1-pᵢ)) — nêu RÕ đây chỉ là minh hoạ, không phải
kết quả từ 1 mô hình đa biến thật, tránh ngộ nhận về độ chính xác.

**Kiểm thử:** hồ sơ nguy cơ cao (Nam, 58 tuổi, BMI 31,8, hút thuốc, huyết áp
148/95) cho 2/3 bệnh ở mức Cao (Cardio 88,3%, Diabetes 83,8%) và 1/3 Trung
bình (Hypertension NHANES 68,3%) → cờ 🔴; hồ sơ nguy cơ thấp (Nữ, 28 tuổi,
BMI 21,0, không hút thuốc) cho cả 3 bệnh ở mức Thấp (5,6%-14,8%) → cờ 🟢 —
phân biệt rõ ràng, đúng hướng lâm sàng kỳ vọng.

### 9.3. Actionable Recourse — đề xuất dựa trên chính mô hình

**Động lực:** Recommendation Engine hiện tại (`recommend.py`) là rule-based
cố định — hạn chế đã tự ghi nhận trong Chương 6. Actionable Recourse
(Wachter, Mittelstadt & Russell, 2017, *"Counterfactual Explanations
without Opening the Black Box"*) thay bằng đề xuất TÍNH TOÁN NGƯỢC từ chính
mô hình đã huấn luyện: "cần thay đổi CHÍNH XÁC bao nhiêu ở đặc trưng nào để
xác suất dự đoán giảm xuống mức nguy cơ thấp hơn?" — khác What-if Analysis
(đã có, để người dùng TỰ khám phá) ở chỗ đây TỰ ĐỘNG dò ngược ra giá trị
mục tiêu và xếp hạng theo mức thay đổi cần thiết.

**Giới hạn phạm vi có chủ đích:** chỉ tính trên đặc trưng LỐI SỐNG thật sự
thay đổi được (BMI, hút thuốc, vận động, giấc ngủ, rượu bia) — KHÔNG tính
trên tuổi/giới tính (không đổi được) hay chỉ số xét nghiệm/sinh hiệu (HbA1c,
glucose, huyết áp đo được, cholesterol — đây là KẾT QUẢ của bệnh, đề xuất
"hãy giảm glucose máu" là vô nghĩa/lặp vòng vì đó chính là tiêu chuẩn chẩn
đoán). Hypertension (Kaggle) bị loại khỏi tính năng này — mô hình không có
tín hiệu thật (Chương 3.5) nên đề xuất recourse từ mô hình này không có ý
nghĩa lâm sàng.

**Thuật toán:** dò tuyến tính (bounded linear search, khoảng giá trị hợp lý
sinh lý, vd. BMI∈[15,45]) cho từng đặc trưng số, holding các đặc trưng khác
cố định, tìm giá trị mục tiêu nhỏ nhất để xác suất vượt qua ngưỡng mức nguy
cơ liền dưới; với đặc trưng nhị phân (hút thuốc, vận động), tính trực tiếp
xác suất khi đảo giá trị; cuối cùng thử kết hợp TẤT CẢ đòn bẩy nhị phân có
hại + đòn bẩy số dễ nhất còn thiếu.

**Kết quả kiểm thử (Cardio, ca nguy cơ Cao — Nam 55 tuổi, hút thuốc, uống
rượu, không vận động, huyết áp 150/95):** một mình BMI không đủ để đạt mục
tiêu (không tìm được giá trị hợp lý trong khoảng [15,45] để hạ xuống mức
Trung bình); từng đòn bẩy nhị phân đơn lẻ (bỏ thuốc, bỏ rượu, tăng vận động)
chỉ giảm nhẹ; kết hợp CẢ 3 vẫn KHÔNG đủ (0,868→0,831, chưa dưới ngưỡng
0,70) — kết quả trung thực, phản ánh đúng thực tế lâm sàng: ca có nhiều yếu
tố nguy cơ cố định (tuổi, huyết áp đã cao) thì thay đổi lối sống một mình
không đủ, cần tư vấn bác sĩ, KHÔNG bị phóng đại thành "chỉ cần đổi lối sống
là hết nguy cơ". **Phát hiện phụ đáng chú ý:** ở cả Cardio và Hypertension
NHANES, đòn bẩy "vận động thể chất" khi đảo riêng lẻ đôi khi làm xác suất
tăng nhẹ (vd. Cardio: 0,868→0,871) — một quan sát phản trực giác nhưng được
báo cáo trung thực thay vì che giấu, có thể phản ánh nhiễu ở một đặc trưng
có ảnh hưởng yếu trong mô hình cây quyết định, hoặc yếu tố gây nhiễu
(confounding) trong dữ liệu khảo sát gốc — cần thận trọng khi diễn giải,
không nên dùng để kết luận "vận động không có lợi".

---



Đề tài đã xây dựng và kiểm chứng thực nghiệm một kiến trúc dùng chung, kết
hợp Machine Learning và Deep Learning, có khả năng giải thích, trên 3 bài
toán y tế thật (Tăng huyết áp, Bệnh tim mạch, Đái tháo đường), đánh giá bằng
**Nested Stratified 5-Fold Cross-Validation (outer=5, inner=3)** trên 100%
cỡ mẫu — cho cả việc CHỌN thuật toán lẫn ƯỚC LƯỢNG hiệu năng, thay thế cách
chia train/test 80/20 một lần của phiên bản trước lẫn cách đánh giá
Out-Of-Fold đơn thuần (chọn thuật toán bằng chính con số sẽ báo cáo) của
bản rà soát trước đó. Hai trong ba
bài toán (Đái tháo đường, Bệnh tim mạch) cho kết quả tốt và phù hợp với y
văn, được xác nhận qua đối chiếu benchmark độc lập.

Đóng góp có giá trị không kém phần kỹ thuật là bước **Dataset Quality
Assessment** (Data Quality + Label Validity + Univariate Leakage Risk Screening), giúp đề tài
**phát hiện và trình bày trung thực** một hạn chế thực nghiệm nghiêm trọng ở
bài toán thứ ba (Tăng huyết áp, bộ Kaggle), sử dụng BẢY phương pháp kiểm
chứng độc lập cùng chỉ về một kết luận: tương quan Pearson, Mutual
Information, SHAP, Label Validity Check, Model Diagnostics (mô hình overfit
rõ rệt, Gap AUC in-sample − Out-Of-Fold = +0,28), Robustness Analysis (AUC
sụt tới 0,25 khi thêm nhiễu nhân tạo), và kiểm định Chi-square đồng mắc (có
ý nghĩa ở NHANES-derived nhưng không có ý nghĩa ở Kaggle cho cùng phép so
sánh). Quan trọng hơn, đề tài không dừng lại ở suy luận gián tiếp mà đã thực
hiện **External Cohort Evaluation bằng dữ liệu NHANES-derived** (mục 3.7): cùng
kiến trúc, cùng pipeline, chỉ đổi dữ liệu đầu vào, Label Validity Check
chuyển từ Fail sang Pass (Cohen's d từ <0,01 lên 2,05) và AUC tăng từ 0,4990
lên 0,7288 — bằng chứng ủng hộ giả thuyết vấn đề nằm ở bộ dữ liệu Kaggle,
đồng thời cho thấy pipeline hoạt động trên một cohort khác; kết quả này chưa
loại trừ khác biệt quần thể, endpoint hoặc complete-case selection. Đáng chú ý,
việc chuyển sang 5-Fold CV còn TỰ ĐỘNG
khắc phục một vấn đề overfitting từng tồn tại ở mô hình NHANES của phiên bản
trước — quy trình lựa chọn mô hình trung thực hơn tự nhiên chọn Logistic
Regression (đơn giản, phù hợp cỡ mẫu nhỏ) thay vì một thuật toán ensemble
phức tạp quá mức.

Đề tài cũng bổ sung **Fairness Analysis** (phát hiện trung thực một chênh
lệch Demographic Parity ~19,6% theo giới tính ở bộ NHANES — sau khi lượng
hoá chính xác trên toàn bộ dữ liệu, mô hình khuếch đại chênh lệch dịch tễ
thật gần gấp đôi, không chỉ phản ánh dịch tễ), thử nghiệm **Fairness
Mitigation bằng Nested 5-Fold CV** (hiệu chỉnh ngưỡng riêng theo nhóm, tìm
và đánh giá trên 2 phần dữ liệu độc lập để tránh lạc quan hoá — giảm FPR Gap
từ 0,2014 xuống 0,0362 và Demographic Parity Gap từ 0,1962 xuống 0,0381,
~82% mỗi chỉ số, dù đánh đổi bằng Equal Opportunity Difference tăng nhẹ —
một cải thiện thực chất, không chỉ minh chứng khái niệm), và **Robustness
Analysis** (xác nhận 3/4 mô hình ổn định trước nhiễu đo lường tới 30%, mô
hình còn lại — Hypertension Kaggle — lộ rõ tính không ổn định, thêm một
bằng chứng độc lập khác cho kết luận dữ liệu vô nghĩa) — những nội dung
thường bị bỏ qua ở các đồ án dự đoán bệnh thông thường nhưng được đánh giá
cao trong các bài báo y sinh nghiêm túc.
Bổ sung thêm ở bản cập nhật này: **DeLong Test** (phát hiện một trường hợp
bất đồng kết luận thú vị với McNemar Test ở Cardio — minh chứng thực nghiệm
cho lý do cần cả hai loại kiểm định), **Precision-Recall Curve**, và **SHAP
Interaction** (phát hiện tương tác Triglycerides×Glucose ở mô hình
Hypertension).

Một đóng góp về tính nghiêm túc học thuật đáng nêu riêng: quá trình rà soát
mã nguồn (Chương 8) đã tự phát hiện và sửa hai lỗi tinh vi. Thứ nhất, trong
Decision Curve Analysis — nơi khoảng ngưỡng "hữu ích lâm sàng" được tính bằng
min/max thay vì đoạn liên tục thực sự, khiến con số công bố ban đầu cho
Hypertension Kaggle (72-89%) phóng đại gần 9 lần so với con số đúng (81-83%).
Thứ hai, trong module Phân tích đồng mắc — khi bổ sung bộ NHANES vào hệ
thống, một hàm dùng chung vô tình kéo NHANES vào bảng so sánh 3 bệnh Kaggle
gốc dù không có cột glucose tương ứng, khiến trang Dashboard hiển thị một cột
dữ liệu rỗng 100% mà không có cảnh báo. Việc chủ động tìm và sửa hai loại lỗi
này — đều không hiện rõ khi chỉ nhìn thoáng qua kết quả — là minh chứng cho
quy trình kiểm chứng nghiêm ngặt của đề tài, không chỉ dừng lại ở lần chạy
đầu tiên cho ra kết quả "trông hợp lý".

Bản cập nhật gần nhất cũng mở rộng Bootstrap CI sang cả Brier Score và
F1-Score (không chỉ AUC), bổ sung diễn giải Y KHOA cho Error Analysis (thay
vì chỉ liệt kê số liệu — vd. phát hiện mô hình Hypertension NHANES bỏ sót
người trẻ nhiều hơn hẳn người già, đúng dịch tễ học nhưng cũng là nhóm hưởng
lợi nhiều nhất từ phát hiện sớm), và bổ sung 4 tính năng cho Dashboard: Model
Card chuẩn hoá, Risk Gauge trực quan, lựa chọn t-SNE/UMAP cho không gian
embedding, và Patient Report dạng PDF tải về được cho từng bệnh nhân.

Nhờ toàn bộ các bổ sung trên, hệ thống không chỉ là một công cụ dự đoán bệnh,
mà là một **pipeline có khả năng tự đánh giá chất lượng dữ liệu, kiểm chứng
chéo với dữ liệu độc lập, và đánh giá công bằng/độ ổn định** trước khi được
tin tưởng triển khai — một đóng góp phương pháp luận có thể tái sử dụng cho
bất kỳ bộ dữ liệu y tế mới nào được thêm vào hệ thống trong tương lai.

Cuối cùng, việc bổ sung **Track A (Sàng lọc không cần xét nghiệm)** song song
với Track B (đầy đủ) — Chương 7 — chuyển đề tài từ một hệ thống chỉ chứng
minh được trên dữ liệu nghiên cứu sang một **mô hình ứng dụng thực tiễn có
thể hình dung được**: sàng lọc chi phí thấp tại cộng đồng, chỉ xét nghiệm cho
nhóm nguy cơ cao — đúng tinh thần khuyến nghị của WHO về sàng lọc bệnh không
lây, và trả lời trực tiếp câu hỏi "đề tài này giúp ích gì ngoài phòng thí
nghiệm".

---

## TÀI LIỆU THAM KHẢO

1. Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions.* NeurIPS.
2. Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system.* ACM SIGKDD.
3. Ke, G., et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.* NeurIPS.
4. Prokhorenkova, L., et al. (2018). *CatBoost: unbiased boosting with categorical features.* NeurIPS.
5. Pedregosa, F., et al. (2011). *Scikit-learn: Machine learning in Python.* JMLR.
6. McNemar, Q. (1947). *Note on the sampling error of the difference between correlated proportions or percentages.* Psychometrika.
7. Interpretable Machine Learning Framework for Diabetes Prediction: Integrating SMOTE Balancing with SHAP Explainability. *Healthcare*, 13(20), 2588 (2025). https://doi.org/10.3390/healthcare13202588
8. Prediction of cardiovascular disease risk based on major contributing features. PMC10036320 (2023).
9. Predicting hypertension using machine learning: Findings from Qatar Biobank Study. *PLOS ONE*. https://doi.org/10.1371/journal.pone.0240370
10. Development of a convenient and effective hypertension risk prediction model... NHANES 2017-March 2020. PMC10510409.
11. Using machine learning on cardiorespiratory fitness data for predicting hypertension: The Henry Ford ExercIse Testing (FIT) Project. PMC5905952.
12. Pruim, R., Horton, N. J., & Kaplan, D. (2023). *NHANES: Data from the US National Health and Nutrition Examination Study.* R package, CRAN. https://cran.r-project.org/package=NHANES
13. Cohen, J. (1988). *Statistical Power Analysis for the Behavioral Sciences* (2nd ed.). Ngưỡng "negligible effect" Cohen's d = 0.2 dùng trong Label Validity Check.
14. Mann, H. B., & Whitney, D. R. (1947). *On a test of whether one of two random variables is stochastically larger than the other.* Annals of Mathematical Statistics.
15. Nguồn dữ liệu: Kaggle — Hypertension Risk Prediction Dataset; Cardiovascular Disease Dataset (sulianova); Diabetes Prediction Dataset; NHANES (CDC, qua R package NHANES, chu kỳ 2009-2012).
