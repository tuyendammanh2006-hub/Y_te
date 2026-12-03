# THREATS TO VALIDITY — Revision V3 (29/11/2026)

Tài liệu này phân biệt **đã giảm/kiểm soát**, **đã định lượng nhưng còn tồn tại**, và **chưa thể xử lý nếu không có dữ liệu nguồn hoặc cohort độc lập**. Không được chuyển một cảnh báo định tính thành kết luận nhân quả hoặc lâm sàng.

## 1. Construct validity — nhãn có đo đúng khái niệm bệnh?

| Vấn đề | Bằng chứng quan sát được | Trạng thái / giới hạn |
|---|---|---|
| Hypertension Kaggle | SBP AUC định hướng 0,5017; DBP AUC 0,5013; Cohen's d gần 0; p lần lượt 0,2804 và 0,3836; κ với ACC/AHA xấp xỉ 0,0005 | **Chưa khắc phục.** Nhãn không nhất quán với hai biến huyết áp quan sát. Không kết luận nhãn ngẫu nhiên/tổng hợp; chỉ dùng làm case study kiểm toán. |
| Diabetes | HbA1c/glucose liên hệ mạnh với nhãn; agreement với rule HbA1c ≥6,5% là 0,8104, κ=0,2721; rule thử nghiệm không phải rule gốc | **Chưa khắc phục.** Chưa rõ quy tắc tạo nhãn và trạng thái đo glucose. Diabetes Full không được diễn giải là phát hiện sớm. |
| NHANES-derived | Nhãn được dự án suy từ SBP≥130 hoặc DBP≥80 theo ACC/AHA 2017 | **Đã làm rõ.** Đây là endpoint dự án suy từ phép đo, không phải chẩn đoán lâm sàng. Legacy complete-case có 19 DBP=0; strict_v3 loại SBP/DBP≤0, n giảm 4.177 xuống 4.158. Mô hình chưa được huấn luyện lại. |
| Cardio | Định nghĩa nhãn không được ghi trong repo. Raw 70.000; tệp cleaned 68.723; 1.277 ID bị loại, 101 SBP/DBP swap, 7 giá trị SBP âm đổi dấu | **Chưa khắc phục.** Cần script/notebook nguồn để xác minh quy tắc xử lý và nhãn. Không coi đối chiếu tệp là bằng chứng về lý do chỉnh sửa. |

## 2. Internal validity — suy luận nội bộ

| Vấn đề | Kiểm soát đã thực hiện | Giới hạn còn lại |
|---|---|---|
| Leakage tiền xử lý | Imputer/scaler/mã hóa đặt trong pipeline fit trên train fold; có tests chống leakage | Cần tiếp tục rà soát từng feature có thể là target proxy; test code không chứng minh không còn mọi dạng leakage. |
| Duplicate sau transform | Thêm `strict_v3`: không clip age <1 thành 1, drop duplicates sau biến đổi; Diabetes duplicates giảm 11→0 | Chưa rerun model bằng strict_v3; tuổi <1 cần xác minh cohort và nhãn gốc. `legacy_v2` vẫn được giữ để tái lập artifact hiện hành. |
| NHANES BP <=0 | Thêm strict_v3 lọc SBP/DBP không dương trước suy nhãn; n giảm 4.177→4.158 | Chưa rerun model/conformal/calibration/fairness trên 4.158 hàng strict_v3. |
| Vector đặc trưng trùng giữa fold | Group CV theo hash vector đặc trưng chính xác trên 4 cấu hình; test overlap giảm về 0; ΔAUC OOF trong khoảng −0,00023 đến +0,00007 | Không phải Group CV theo patient ID, gia đình hay cơ sở; chưa xử lý near-duplicates và phụ thuộc tiềm ẩn. |
| Model selection | Repeated Nested CV 5×3; 5 repeats ở 5 cấu hình, 3 repeats ở hypertension Kaggle; baseline cùng fold | Dùng một dataset hữu hạn; CI Nadeau–Bengio là xấp xỉ, không phản ánh biến thiên cohort mới. |
| Multiple testing | Holm cho cặp baseline định nghĩa trước trong từng dataset | Không hiệu chỉnh xuyên tất cả dataset/endpoint và toàn bộ phân tích khám phá. |
| Calibration | Báo Brier, Log Loss, ECE, calibration slope | ECE phụ thuộc binning; các mô hình weighted/threshold 0,5 có thể cho xác suất và quyết định khác nhau. Cần calibration strict_v3 nếu rerun. |
| Split Conformal | Tách train/calibration/test 60/20/20; coverage và Clopper–Pearson CI được báo cáo | Marginal coverage dưới exchangeability, không đảm bảo theo nhóm/lớp hoặc khi distribution shift. Diabetes Full coverage 89,33% và NHANES-derived 88,88% ở test split. |
| Robustness | Gaussian noise, MCAR, perturbation và dịch chuyển mô phỏng | Chỉ một test split; mô phỏng không thay thế drift thực tế hoặc dữ liệu theo thời gian. |

## 3. External validity — khả năng khái quát hóa

- Chưa có locked test độc lập hoặc cohort ngoại kiểm cùng endpoint cho từng bệnh.
- NHANES-derived không phải external validation của Cardio/Diabetes: endpoint, quần thể, thời điểm và cách lấy mẫu khác nhau; tệp đã resample và không giữ trọng số/biến thiết kế khảo sát.
- URL, uploader, version, ngày truy cập và license của ba bộ Kaggle chưa xác minh. Chi tiết: `data/raw/PROVENANCE_GAP_TABLE.md`.
- Kết quả là hồi cứu; không có prospective validation, đánh giá bác sĩ hoặc thử nghiệm người dùng trong môi trường lâm sàng.

## 4. Fairness và subgroup validity

- Fairness hiện được mô tả trên outer-OOF ở ngưỡng 0,5, sử dụng EOD/DPD/FPR/PPV theo giới tính và tuổi.
- EOD age ở một số dataset cao (Cardio 0,3351; Diabetes 0,2580; NHANES-derived 0,7485). Chưa thể kết luận nguyên nhân hoặc phân biệt đối xử nếu không xem đồng thời subgroup prevalence, cỡ mẫu, sai số ước lượng, định nghĩa nhóm và tính đại diện.
- Chưa có phân tích giao thoa nhiều chiều đầy đủ; chưa có kế hoạch threshold được tiền đăng ký cho ứng dụng cụ thể.
- Không điều chỉnh threshold sau khi nhìn test set để tuyên bố fairness.

## 5. Statistical conclusion validity

- So sánh baseline là paired theo (repeat, outer-fold), dùng Nadeau–Bengio correction và Holm trong từng dataset. Đây là suy luận trong nội bộ sample; không tương đương xác nhận trên cohort độc lập.
- DeLong/McNemar trên OOF cũ là EXPLORATORY vì có phụ thuộc dự đoán và selection; không dùng làm bằng chứng xác nhận mô hình thắng.
- Chỉ số Accuracy/F1 tại threshold cố định không thay thế discrimination, calibration, prevalence và net benefit; report cần tránh nhấn số đơn lẻ.
- Dataset Health Score là heuristic nội bộ với trọng số chủ quan, không phải chuẩn khoa học đã được thẩm định bên ngoài.

## 6. Threats do diễn giải và framework

- SHAP giải thích hành vi mô hình, không chứng minh nhân quả.
- Actionable recourse là counterfactual của mô hình, không phải khuyến nghị điều trị hoặc bảo đảm thay đổi biến sẽ thay đổi bệnh.
- Composite risk và comorbidity cần giả định mô hình hóa rõ ràng; không tự động đại diện cho nguy cơ lâm sàng.
- AutoEncoder embedding chỉ là biểu diễn khám phá; chưa xác nhận cụm tương ứng phenotype sinh học và còn nhạy với seed/scaler.
- Conformal empty set là trạng thái không nhãn nào đạt ngưỡng; không hiển thị như âm tính.

## 7. Kết quả kiểm thử phần mềm và môi trường

- Regression tests tập trung cho cleaning policy, pipeline, nested CV và conformal trong revision này: **42 passed**.
- Phát hành trước có log `226 passed, 1 warning` ngày 28/11/2026 trong Python 3.12.7 / Windows 11. Đây là log lịch sử.
- Lần chạy toàn bộ trong môi trường hiện tại dừng ở test Cleanlab do package `cleanlab` chưa cài. Vì vậy không tuyên bố tái xác nhận 226 tests trong môi trường hiện tại.
- Dashboard được kiểm tra bằng Streamlit AppTest, không phải trình duyệt thật; chưa kiểm tra đầy đủ khả năng chạy trên máy khác.

## 8. Quy tắc không được vi phạm khi báo cáo

1. Không gọi NHANES-derived là ngoại kiểm của Cardio/Diabetes.
2. Không gọi Diabetes Full AUC 0,9787 là bằng chứng phát hiện sớm.
3. Không gọi Hypertension Kaggle là mô hình dự báo tăng huyết áp có giá trị.
4. Không gán số liệu `legacy_v2` cho dữ liệu `strict_v3`.
5. Không tuyên bố fairness, causal effect, clinical validation hoặc clinical readiness từ kết quả hiện tại.
6. Chỉ thay kết quả legacy bằng strict_v3 sau khi chạy lại và lưu đầy đủ CV, baseline, calibration, conformal, fairness, robustness, SHAP và manifest.
