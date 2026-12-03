# ĐÁNH GIÁ ĐỀ TÀI THEO KHUNG TIÊU CHÍ HỘI ĐỒNG NCKH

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


> Đánh giá dưới đây dùng đúng khung 5 tiêu chí đã thống nhất trước đó (Tính
> mới/ý tưởng, Phương pháp nghiên cứu, Chất lượng kết quả, Phân tích & thảo
> luận, Trình bày & ứng dụng), chấm điểm trung thực dựa trên trạng thái THỰC
> TẾ của code/dữ liệu/kết quả trong repo này — không tô hồng.

---

## 1. Tính mới, ý tưởng (trọng số tham khảo 20–25%)

**Điểm mạnh:**
* **Conformal Prediction (Chương 9.1):** thay vì chỉ 1 xác suất điểm, tính
  TẬP DỰ ĐOÁN có đảm bảo độ phủ thống kê HÌNH THỨC (distribution-free) theo
  từng ca — kỹ thuật hiện đại (Vovk et al. 2005; Sadinle et al. 2019), hiếm
  gặp ở đồ án sinh viên. Tận dụng trực tiếp xác suất Out-Of-Fold sẵn có làm
  tập hiệu chỉnh, không cần dữ liệu/tính toán thêm. Kết quả cho bằng chứng
  định lượng độc lập MỚI: 75,3% ca Hypertension Kaggle "không chắc chắn" so
  với 0% ở Diabetes — củng cố thêm luận điểm cốt lõi của đề tài bằng một
  công cụ hoàn toàn khác với những công cụ đã dùng trước đó.
* **Composite Cardiometabolic Risk Score (Chương 9.2):** biến phát hiện đồng
  mắc (đã kiểm định Chi-square có ý nghĩa trên NHANES-derived) thành một SẢN
  PHẨM cụ thể — 1 trang Dashboard kết hợp 3 mô hình Track A cho 1 người, có
  cờ cảnh báo "Hội chứng chuyển hóa" — không chỉ dừng ở 1 bảng thống kê đồng
  mắc như trước, mà chuyển hoá thành công cụ hỗ trợ quyết định.
* **Actionable Recourse (Chương 9.3):** khắc phục hạn chế "Recommendation
  Engine rule-based" đã tự ghi nhận — thay bằng đề xuất TÍNH TOÁN từ chính
  mô hình (Wachter et al. 2017), tự động dò ra chính xác cần thay đổi bao
  nhiêu ở đặc trưng lối sống nào. Trung thực báo cáo cả trường hợp KHÔNG đủ
  (ca nguy cơ nặng, đổi lối sống không đủ hạ 1 mức) và phát hiện phản trực
  giác (đòn bẩy "vận động" đôi khi làm tăng nhẹ xác suất) — không tô hồng
  kết quả.
* Kiến trúc dùng chung (Adaptive Pipeline) được kiểm chứng thực nghiệm trên 3
  bài toán khác nhau bằng cùng 1 bộ hàm xử lý — không chỉ dừng ở mô tả lý
  thuyết.
* Phân tích đồng mắc liên bệnh khai thác đặc trưng dùng chung giữa 3 bộ dữ
  liệu độc lập — nội dung không có trong hầu hết đồ án dự đoán bệnh đơn lẻ.
* Hybrid ML + DL: AutoEncoder chỉ đảm nhận đúng vai trò học biểu diễn, không
  "nhét" Deep Learning vào chỉ để có trong danh sách công nghệ.
* **Dataset Quality Assessment (Data Quality + Label Validity + Leakage
  Check):** rất nhiều đồ án dự đoán bệnh chỉ có `Dataset → Train → Accuracy`;
  đề tài này có thêm bước `Dataset → Quality Check → Label Validity Check →
  Leakage Check → Train → Evaluation`, tự động, dùng chung cho cả 3 bệnh, với
  **ngưỡng định lượng tường minh** cho mọi kết luận Pass/Warning/Fail và điểm
  tổng hợp Dataset Health Score (0-100) dễ nắm bắt.
* **Track A/B (Sàng lọc vs Đầy đủ):** ý tưởng ứng dụng thực tiễn cụ thể — chỉ
  cần khai báo `lab_features` trong config, hệ thống tự huấn luyện lại và so
  sánh 2 biến thể mô hình, trả lời câu hỏi triển khai thật "mất bao nhiêu độ
  chính xác khi bỏ xét nghiệm máu".

**Điểm cần lưu ý khi bảo vệ:**
* Từng thành phần riêng lẻ (SHAP, AutoEncoder, Similarity Search, kiểm định
  McNemar, Conformal Prediction, Counterfactual Explanation) đều là kỹ thuật
  đã có trong y văn/ML; tính mới nằm ở việc **tích hợp và kiểm chứng đồng
  thời trên 3 bài toán, cộng với việc chuyển hoá thành sản phẩm ứng dụng cụ
  thể** (Composite Score, Actionable Recourse), không phải ở bản thân từng
  kỹ thuật đơn lẻ. Cần nói rõ điều này để tránh bị hỏi "kỹ thuật này có gì
  mới" — câu trả lời đúng là "kỹ thuật không mới, nhưng ứng dụng tích hợp
  đồng thời + validate trên dữ liệu thật (NHANES) + tự phát hiện hạn chế của
  chính mình thì hiếm gặp ở quy mô 1 đồ án".
* Composite Risk Score cần giải thích rõ RANH GIỚI phương pháp khi bảo vệ:
  đây là 3 lượt suy luận độc lập trên 1 người thật, KHÔNG phải 1 mô hình đa
  biến huấn luyện trên dữ liệu liên kết bệnh nhân — nếu trình bày mập mờ có
  thể bị hiểu nhầm là đã giải quyết được hạn chế "3 cohort độc lập" (chưa
  giải quyết, chỉ né được vấn đề bằng cách không cần dữ liệu liên kết).

**Tự đánh giá:** Tốt, tiệm cận mức cạnh tranh cấp thành phố/cấp bộ nếu trình
bày đúng trọng tâm 3 ý tưởng mới ở Chương 9 thay vì chỉ nói về Adaptive
Pipeline.

---

## 2. Phương pháp nghiên cứu (trọng số tham khảo 25–30%)

**Điểm mạnh:**
* Pipeline config-driven, tách biệt rõ cấu hình (`config.py`) và logic xử lý
  (`data_pipeline.py`) — kiểm tra được bằng cách đọc code, không phải lời nói.
* So sánh có hệ thống 5 thuật toán bằng **Stratified 5-Fold Cross-Validation
  (Out-Of-Fold)** — đây là phương pháp đánh giá DUY NHẤT của toàn bộ đề tài
  (không còn chia train/test 80/20 một lần), dùng được 100% cỡ mẫu để đánh
  giá, không chọn 1 mô hình rồi báo cáo như thể đó là lựa chọn duy nhất.
* Recommendation Engine minh bạch là rule-based (không giả vờ là hệ chẩn
  đoán y khoa) — thể hiện nhận thức đúng về giới hạn đạo đức.

**Điểm cần lưu ý khi bảo vệ:**
* AutoEncoder dùng `MLPRegressor` thay PyTorch (lý do hạ tầng, đã ghi rõ
  trong README/báo cáo) — cần chủ động nói trước, đừng để hội đồng phát hiện
  và đặt câu hỏi "sao lại không dùng đúng công nghệ đã đề xuất".
* ✅ ~~Ablation Study tính trên 1 lần chạy đơn~~ — đã khắc phục: Ablation
  Study nay được lặp lại qua 5 seed của Stratified 5-Fold CV (Repeated
  K-Fold) cho 3/4 bộ dữ liệu, xác nhận kết quả cực kỳ ổn định (std ≤0,0008).

**Tự đánh giá:** Tốt, đây là phần mạnh nhất của đề tài.

---

## 3. Chất lượng kết quả (trọng số tham khảo 20–25%)

| Bài toán | ROC-AUC (Nested 5-Fold CV, Out-Of-Fold — HISTORICAL) | Đối chiếu benchmark |
|---|---:|---|
| Đái tháo đường | 0,9787 | Trong khoảng hợp lý so với nghiên cứu cùng bộ dữ liệu (AUC 0,998) |
| Bệnh tim mạch | 0,8014 | Gần khớp nghiên cứu cùng bộ dữ liệu (AUC 0,81) |
| Tăng huyết áp (Kaggle) | 0,4990 | Label Validity Check báo ❌ Fail — xem giải thích dưới |
| **Tăng huyết áp (NHANES-derived)** | **0,7288** | Label Validity Check báo ✅ **Pass** (Cohen's d=2,05) |

**Điểm mạnh:** 3/4 kết quả không chỉ "cao" mà còn được xác nhận độc lập bằng
benchmark có trích dẫn thật — tránh được lỗi phổ biến là báo cáo AUC cao mà
không biết cao so với cái gì.

**Cập nhật quan trọng (đã hoàn thành Independent Dataset Evaluation bằng NHANES-derived):**
bài toán Tăng huyết áp không còn là điểm trừ đơn thuần — đề tài đã CHỨNG MINH
bằng thực nghiệm trực tiếp (không chỉ suy luận) rằng cùng kiến trúc pipeline
hoạt động tốt (AUC 0,7288, Label Validity Pass, Cohen's d=2,05) khi áp dụng
lên dữ liệu NHANES-derived, và phát hiện đúng vấn đề (AUC≈0,4990, Label
Validity Fail, Cohen's d<0,01) khi dữ liệu có vấn đề. Đây là bằng chứng mạnh
nhất có thể có để thuyết phục hội đồng rằng hạn chế nằm ở NGUỒN DỮ LIỆU
Kaggle cụ thể, không phải ở phương pháp hay năng lực triển khai của đề tài.

**Tự đánh giá:** Tốt (3/4 kết quả dự đoán thành công có đối chứng benchmark +
1 ca kiểm định chất lượng dữ liệu có ngưỡng định lượng rõ ràng, được xác
nhận bằng independent dataset evaluation thật thay vì chỉ suy luận gián tiếp).

---

## 4. Phân tích, thảo luận (trọng số tham khảo 15–20%)

**Điểm mạnh — đây là tiêu chí đề tài làm tốt nhất so với mặt bằng chung:**
* Phát hiện dữ liệu Tăng huyết áp không có tín hiệu được kiểm chứng bằng
  **6 phương pháp độc lập** (tương quan Pearson, Mutual Information, SHAP,
  AUC 5 mô hình, Model Diagnostics — Gap AUC in-sample − Out-Of-Fold +0,28,
  và Robustness Analysis — AUC sụt 0,25 khi thêm nhiễu nhân tạo) — không kết
  luận vội từ 1 con số.
* Kiểm định thống kê phát hiện một trường hợp **McNemar và DeLong bất đồng
  kết luận** ở Cardio: McNemar (so sánh nhãn dự đoán tại ngưỡng 0,5) cho
  p=0,2757 (không ý nghĩa), nhưng DeLong (so sánh trực tiếp AUC dựa trên
  toàn bộ đường cong ROC) cho p=0,0010 (có ý nghĩa) — chủ động trình bày cả
  hai kết quả trái chiều thay vì chỉ chọn kết quả thuận lợi hơn, và giải
  thích đúng lý do thống kê của sự bất đồng (McNemar mất thông tin do chỉ
  nhìn 1 ngưỡng, DeLong giữ nguyên toàn bộ phân phối xác suất).
* Ablation Study tách được đóng góp của Feature Engineering so với việc chọn
  thuật toán — kết luận có giá trị phương pháp luận (không chỉ báo cáo số).
* Benchmark đối chiếu dùng trích dẫn thật, không bịa số liệu, kể cả khi kết
  quả (Tăng huyết áp) là bất lợi cho đề tài.
* **Model Diagnostics (Data Leakage/Overfitting/Underfitting)** cho toàn bộ
  7 tổ hợp bệnh×track, đánh giá bằng AUC in-sample so với AUC Out-Of-Fold —
  phát hiện đáng chú ý: dưới phương pháp 80/20 cũ, mô hình NHANES từng
  overfit đáng kể (Gap~0,21); sau khi chuyển sang 5-Fold CV, quy trình LỰA
  CHỌN MÔ HÌNH trung thực hơn tự động chọn Logistic Regression thay vì
  CatBoost cho bộ này, Gap giảm còn +0,0037 — một cải thiện tự nhiên đến từ
  chính việc đổi phương pháp đánh giá, không cần can thiệp thủ công.
* **Fairness Mitigation (Nested 5-Fold CV):** không dừng ở phát hiện chênh
  lệch giới tính mà thử nghiệm giải pháp (hiệu chỉnh ngưỡng riêng theo
  nhóm), tìm và đánh giá trên 2 phần dữ liệu độc lập để tránh lạc quan hoá,
  đo được cải thiện thật (FPR Gap từ 0,2014 xuống 0,0362, DP Gap giảm ~82%)
  VÀ trình bày trung thực đánh đổi (TPR Gap tăng từ 0,098 lên 0,142) —
  đúng tinh thần "không chỉ phát hiện vấn đề mà còn thử nghiệm giải pháp,
  và tự kiểm chứng giải pháp đó bằng phương pháp nghiêm ngặt".
* **Ablation đa seed (Repeated 5-Fold CV):** xác nhận kết quả cực kỳ ổn định
  ở cả 3 bộ dữ liệu được kiểm tra (std ≤0,0008 mọi giai đoạn) — củng cố độ
  tin cậy, khác với lo ngại trước đây về việc CatBoost không ổn định ở
  NHANES (nay đã được giải quyết ở gốc rễ nhờ CV chọn đúng mô hình đơn giản
  hơn thay vì cần "vá" bằng ablation).
* **Tự phát hiện và sửa lỗi qua code review (2 lỗi, qua 3 đợt rà soát):**
  (1) Decision Curve Analysis — khoảng ngưỡng "hữu ích lâm sàng" được tính
  bằng min/max thay vì đoạn liên tục, khiến con số ban đầu cho Hypertension
  Kaggle (72-89%) phóng đại gần 9 lần so với con số đúng (81-83%); (2) module
  Phân tích đồng mắc — khi bổ sung NHANES, một hàm dùng chung vô tình kéo
  NHANES vào bảng so sánh 3 bệnh Kaggle dù thiếu cột glucose tương ứng,
  khiến Dashboard hiển thị 1 cột dữ liệu rỗng 100% mà không cảnh báo. Việc
  chủ động tìm ra 2 loại lỗi không hiển nhiên này qua rà soát thủ công
  (không chỉ dựa vào kiểm thử tự động, và ở đợt rà soát thứ 3 mới phát hiện
  ra lỗi thứ 2 — khi chủ động chạy lại TOÀN BỘ 8 notebook thay vì chỉ 3
  notebook có vẻ "liên quan") là minh chứng cho tính nghiêm túc của quy
  trình.
* **Error Analysis nay có diễn giải y khoa** (đã khắc phục hạn chế từng ghi
  nhận): không chỉ báo FN Rate theo nhóm mà đối chiếu HƯỚNG chênh lệch thực
  tế với kiến thức dịch tễ học từng bệnh — vd. NHANES: mô hình bỏ sót người
  trẻ tăng huyết áp nhiều hơn hẳn người già (15,7% vs 2,7%), đúng dịch tễ
  học (huyết áp tăng theo tuổi) nhưng cũng là nhóm hưởng lợi nhiều nhất từ
  phát hiện sớm — một quan sát có giá trị lâm sàng thật, không chỉ là số liệu.
* **Ablation định tính cấp hệ thống:** nhận diện đúng rằng SHAP/Embedding/
  Calibration/Fairness Mitigation là công cụ giải thích/hậu xử lý chứ không
  phải đặc trưng đầu vào — nên đánh giá đóng góp theo "mất năng lực gì nếu bỏ"
  thay vì ép đo bằng AUC (tránh phép đo vô nghĩa hoặc gây hiểu lầm).

**Tự đánh giá:** Tốt — đây là tiêu chí đề tài có lợi thế cạnh tranh rõ nhất.

---

## 5. Trình bày, ứng dụng (trọng số tham khảo 10–15%)

**Điểm mạnh:**
* Dashboard 10 trang, chạy được thật (không phải mockup), tích hợp SHAP/
  Similarity/Comorbidity/Đánh giá chuyên sâu/Model Diagnostics/What-if
  Analysis/**Model Card**/**Risk Gauge**/**t-SNE-UMAP**/**Patient Report PDF**
  trực tiếp theo input người dùng nhập — không chỉ hiển thị Accuracy và ROC
  như một dashboard đơn giản.
* README, báo cáo, và cả 8 notebook đều đã được xác nhận nhất quán về mặt số
  liệu (cùng lấy từ `reports/*.json` và `models/*_metadata.json`; toàn bộ 8
  notebook đã chạy lại thành công, 0 lỗi — xem Chương 8.6 báo cáo) — giảm rủi
  ro bị hỏi "sao số trong slide/notebook khác số trong báo cáo".
* ✅ Dashboard đã có validate input cơ bản (kiểm tra huyết áp tâm thu >
  tâm trương, tổ hợp chiều cao/cân nặng cho BMI hợp lý) trước khi dự đoán.
* ✅ Có PPTX thật cho phần đề xuất ý tưởng (`De_xuat_y_tuong_NCKH.pptx`).
* **Track A (Sàng lọc không xét nghiệm)** — Chương 7 của `final_report.md` —
  chuyển đề tài từ "hệ thống dự đoán trong phòng thí nghiệm" sang có một **mô
  hình ứng dụng thực tiễn cụ thể, có thể trình bày ngay**: sàng lọc phân tầng
  tại cộng đồng, đúng tinh thần khuyến nghị WHO.

**Điểm cần lưu ý:**
* Chưa có PPTX trình bày KẾT QUẢ cuối cùng (với số liệu NHANES, Fairness,
  Track A/B, Model Diagnostics) — chỉ mới có PPTX đề xuất ý tưởng ban đầu.
  **Đây là việc còn lại duy nhất có ảnh hưởng đến điểm trình bày.**

**Tự đánh giá:** Tốt (đã xử lý validate input + có ứng dụng thực tiễn cụ thể
Track A/B + 4 tính năng Dashboard mới); chỉ còn thiếu 1 file PPTX kết quả để
đạt điểm tối đa.

---

## TỔNG KẾT

| Tiêu chí | Trọng số | Tự đánh giá |
|---|---:|---|
| Tính mới, ý tưởng | 20–25% | Tốt (Dataset Quality Assessment + Independent Dataset Evaluation + Track A/B) |
| Phương pháp nghiên cứu | 25–30% | Tốt (Stratified 5-Fold CV thay 80/20, DeLong+McNemar, SHAP Interaction) |
| Chất lượng kết quả | 20–25% | Tốt (3/4 kết quả thành công, independent dataset evaluation thật, đã tự kiểm tra overfitting) |
| Phân tích, thảo luận | 15–20% | Tốt (điểm mạnh nhất — Fairness + Robustness + Model Diagnostics) |
| Trình bày, ứng dụng | 10–15% | Tốt (đã validate input + có ứng dụng thực tiễn Track A/B; chỉ thiếu PPTX kết quả) |

**Nhận định chung:** đề tài giờ đạt mức Tốt ở **cả 5/5 tiêu chí** (trước là
4/5). Việc bổ sung Track A/B và Model Diagnostics không chỉ lấp khoảng trống
cuối cùng ("Trình bày, ứng dụng") mà còn củng cố thêm tiêu chí "Phân tích,
thảo luận" (vốn đã mạnh nhất) bằng một lớp tự kiểm tra kỹ thuật (leakage/
overfitting/underfitting) mà rất ít đồ án sinh viên thực hiện đầy đủ. Việc
còn lại duy nhất mang tính hình thức (PPTX trình bày kết quả cuối) không ảnh
hưởng đến nội dung khoa học của đề tài.

**Việc nên làm trước khi nộp/bảo vệ (theo thứ tự ưu tiên):**
1. ✅ ~~Tái định khung phần Hypertension thành Label Validity Analysis~~
2. ✅ ~~Thêm Dataset Quality Assessment vào pipeline và Dashboard~~
3. ✅ ~~Bổ sung dữ liệu Tăng huyết áp thật (NHANES) để đối chứng trực tiếp~~
4. ✅ ~~Sửa lỗi mất tên đặc trưng sau ColumnTransformer~~
5. ✅ ~~Bổ sung Fairness Analysis và Robustness Analysis~~
6. ✅ ~~Bổ sung Track A/B (Sàng lọc vs Đầy đủ)~~
7. ✅ ~~Kiểm tra Data Leakage/Overfitting/Underfitting (Model Diagnostics)~~
8. ✅ ~~Thêm validate input cơ bản cho Dashboard~~
9. ✅ ~~Cập nhật notebook (08) cho NHANES/Track A-B/Model Diagnostics~~
10. ✅ ~~Thay chia train/test 80/20 bằng Stratified 5-Fold Cross-Validation~~
    (Out-Of-Fold) làm phương pháp đánh giá chính thức cho toàn bộ đề tài.
11. ✅ ~~Bổ sung DeLong Test, Precision-Recall Curve, SHAP Interaction~~
12. ✅ ~~Lặp Ablation Study qua nhiều seed để báo cáo mean ± std~~
13. ✅ ~~Tìm hiểu sâu nguyên nhân Demographic Parity ~20% ở NHANES~~ (mô hình
    khuếch đại chênh lệch dịch tễ thật gần gấp đôi, đã thử nghiệm Fairness
    Mitigation)
14. ✅ ~~Mở rộng Bootstrap CI sang Brier Score và F1-Score~~
15. ✅ ~~Viết diễn giải y khoa cho Error Analysis~~ (không chỉ mô tả số liệu)
16. ✅ ~~Fairness Mitigation dùng Nested 5-Fold CV~~ thay vì cùng tập OOF
17. ✅ ~~Model Card, Risk Gauge, t-SNE/UMAP, Patient Report PDF~~
18. ✅ ~~Chạy lại và kiểm tra toàn bộ 8/8 notebook~~ (phát hiện thêm 1 lỗi ảnh
    hưởng Dashboard đang chạy — xem Chương 8.6 báo cáo)
19. Dựng file `.pptx` trình bày KẾT QUẢ cuối cùng — **việc duy nhất còn lại**.
