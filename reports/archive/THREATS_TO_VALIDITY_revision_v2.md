# THREATS TO VALIDITY (revision V2)

Các con số trích dẫn bên dưới là kết quả đo trực tiếp, kèm artifact nguồn. Số hiệu năng nằm trong `reports/results/`.

## 1. Construct validity (nhãn có đo đúng khái niệm bệnh?)
- **Hypertension Kaggle:** nhãn không có liên hệ thống kê với huyết áp trong cùng bảng (AUC đơn biến ≈ 0.5, Cohen κ ≈ 0 so với quy tắc huyết áp chuẩn; `reports/experiments/label_validity/hypertension_label_validity_extended.json`). Đây là bằng chứng **nhất quán với** việc nhãn không phản ánh huyết áp đo được, nhưng không chứng minh cơ chế sinh nhãn (ví dụ "ngẫu nhiên hoàn toàn" hay "tổng hợp") và nguồn gốc dữ liệu chưa xác minh. Bộ dữ liệu chỉ được dùng như case study chất lượng dữ liệu.
- **Diabetes:** nhãn không khớp quy tắc chuẩn HbA1c ≥ 6.5% (agreement ≈ 0.81, κ ≈ 0.27 trong cùng artifact), có thể do định nghĩa nguồn khác, glucose không rõ đo lúc đói/ngẫu nhiên, hoặc nhiễu nhãn. Chưa xác minh được. HbA1c và glucose gần với định nghĩa nhãn ⇒ AUC Track B (Full) không được dùng để nói về phát hiện sớm.
- **NHANES:** nhãn do dự án tự dẫn xuất từ BPSysAve/BPDiaAve theo ACC/AHA 2017; đây là endpoint dẫn xuất từ đo lường một thời điểm (trung bình), không phải chẩn đoán lâm sàng. 37 hàng có BPDiaAve = 0 (không hợp lý sinh lý) chưa được xử lý.
- **Cardio:** định nghĩa nhãn `cardio` không được ghi; file phân tích là bản "cleaned" chưa có tài liệu quy tắc (bỏ 1,277 hàng; đảo lại 101 cặp ap_hi/ap_lo; đổi dấu 7 giá trị âm). Biến định nghĩa/ảnh hưởng nhãn (huyết áp) đã bị can thiệp không có tài liệu.

## 2. Internal validity (suy luận nội bộ)
- **Nested CV chọn mô hình:** repeated nested CV loại bỏ selection bias trong ước lượng, nhưng mọi lần lặp dùng chung một dataset hữu hạn ⇒ CI không bao phủ biến thiên quần thể.
- **Hiệu chỉnh Nadeau–Bengio** là xấp xỉ; độ bao phủ thực tế của CI chưa được kiểm chứng bằng mô phỏng trong dự án.
- **Trùng đặc trưng giữa train/test:** Cardio ~2.3% hàng test của outer-fold đầu có bản sao vector đặc trưng trong train (139 mâu thuẫn nhãn); Diabetes ~0.2%; NHANES và Hypertension Kaggle không có (`reports/experiments/leakage_audit/summary.json`). Tác động nhỏ nhưng chưa xử lý bằng Group CV.
- **Diabetes còn 11 hàng trùng** sau `clean()` vì `clip(age ≥ 1)` chạy sau `drop_duplicates()`. Không sửa để không đổi kết quả lịch sử; có test khoá số lượng.
- **Split conformal:** thuật toán chọn bằng inner CV chỉ trên train; mô hình đóng băng được huấn luyện trên 60% dữ liệu, khác mô hình triển khai (100%). Coverage đo trên một tập test (một seed chia) có sai số lấy mẫu (Clopper–Pearson được báo cáo); lặp 20 lần chia chỉ để xem biến thiên (tập test lặp chồng lấn train của split chính).
- **Robustness** chạy trên một tập test độc lập duy nhất; mô phỏng nhiễu/thiếu/dịch chuyển không phải drift thực tế. Với mô hình tuyến tính, AUC bất biến với dịch chuyển hằng số nên dịch chuyển chỉ thể hiện ở calibration.
- **Mất cân bằng và class_weight:** một số mô hình dùng trọng số lớp nên xác suất không hiệu chuẩn (vd. Diabetes có xác suất trung bình ≫ tỉ lệ bệnh); F1/Sens/Spec ở ngưỡng 0.5 phụ thuộc điều này.

## 3. External validity (khái quát hoá)
- Không có cohort độc lập cùng endpoint; NHANES (endpoint dẫn xuất, dân số Mỹ, dữ liệu resample không trọng số khảo sát) không phải ngoại kiểm của Cardio hay Diabetes.
- Các dataset Kaggle: nguồn, thời điểm, quần thể, license chưa xác minh (`data/raw/PROVENANCE_GAP_TABLE.md`).
- Kết quả không phải kiểm chứng lâm sàng, không phải kiểm chứng tiền cứu (prospective).

## 4. Statistical conclusion validity
- Nhiều so sánh: Holm trong từng dataset trên cặp định nghĩa trước; không hiệu chỉnh xuyên dataset.
- Số seed của Controlled Label Noise: 10 (detector), 3 (model impact, health score). Tỉ lệ gắn cờ gần 0/1 phản ánh tính xác định của detector ở n lớn hơn là "độ chắc chắn".
- DeLong/McNemar cũ trên OOF là EXPLORATORY (giả định độc lập bị vi phạm; chọn cặp từ cùng dữ liệu).

## 5. Threats đặc thù của framework đề xuất
- **Dataset Health Score** là heuristic với trọng số chủ quan; chưa có chuẩn quốc tế; chỉ được kiểm tra bằng nhiễu nhân tạo ở 3 dataset.
- **Label Validity Assessment** chỉ áp dụng khi có biến định nghĩa lâm sàng kỳ vọng liên quan đến nhãn; nó phát hiện sự **không nhất quán** nhãn–biến, không xác định được nhãn nào sai.
- **Controlled Label Noise:** "clean" là nhãn gốc, có thể đã có nhiễu sẵn; instance-level detector dùng cùng biến định nghĩa nên phụ thuộc chất lượng của chúng.
- **Phần diễn giải:** SHAP mô tả hành vi mô hình, không phải nhân quả; Actionable Recourse là counterfactual theo mô hình, không phải bằng chứng can thiệp; Composite risk giả định độc lập có điều kiện giữa 3 bệnh; embedding AutoEncoder chưa có kiểm chứng ý nghĩa sinh học và nhạy với scaler/seed (`reports/experiments/embedding_evaluation/`).

## 6. Giới hạn do môi trường kiểm chứng
1 CPU, ~3 GB RAM: cấu hình RESEARCH (5 repeat; Hypertension Kaggle 3 repeat, bỏ RandomForest) thay vì cấu hình tối đa; không kiểm thử Dashboard bằng trình duyệt thật (chỉ `streamlit.testing.AppTest`); chưa kiểm tra giải nén/chạy trên máy khác.
