# Y_te_v2: Kiểm toán độ tin cậy trong học máy y tế đa bộ dữ liệu và đánh giá sai lệch

**Bản thảo nghiên cứu – Revision V3 | 29/11/2026**  
**Phạm vi:** nghiên cứu hồi cứu trên dữ liệu công khai; nguyên mẫu nghiên cứu, không phải công cụ chẩn đoán.

> **Quy ước đọc số liệu:** Các kết quả mô hình, calibration, Split Conformal, fairness và robustness trong báo cáo này được tạo từ chính sách làm sạch `legacy_v2` (artifact ngày 28/11/2026). `strict_v3` là chính sách làm sạch mới được thêm để kiểm toán độ nhạy dữ liệu; đã kiểm thử ở mức pipeline nhưng **chưa huấn luyện lại mô hình**. Không được gán các chỉ số mô hình legacy cho strict_v3.

## Tóm tắt

Nghiên cứu trình bày Y_te_v2, một khung học máy y tế đa bộ dữ liệu đặt trọng tâm vào kiểm toán chất lượng dữ liệu, tính hợp lệ nhãn và nguy cơ sai lệch trước khi diễn giải hiệu năng. Bốn bộ dữ liệu gồm Cardio, Diabetes, Hypertension Kaggle và NHANES-derived được đánh giá bằng Repeated Nested Cross-Validation, ba baseline đơn giản, kiểm định ghép cặp Nadeau–Bengio và hiệu chỉnh Holm, cùng các phân tích calibration, Split Conformal Prediction, fairness, robustness và SHAP. ROC-AUC của các cấu hình legacy_v2 lần lượt là 0,8016 (Cardio Full), 0,7908 (Cardio Screening), 0,9787 (Diabetes Full), 0,8302 (Diabetes Screening), 0,4990 (Hypertension Kaggle) và 0,7270 (NHANES-derived). So với Age+BMI Logistic Regression, chênh lệch AUC là +0,1330 ở Cardio Full, +0,1222 ở Cardio Screening, +0,0177 ở Diabetes Screening, −0,0020 ở Hypertension Kaggle và +0,0267 ở NHANES-derived. AUC Diabetes Full cao (+0,1662 so với baseline) nhưng HbA1c/glucose gần định nghĩa nhãn nên không được diễn giải là phát hiện sớm. Kiểm toán độ nhạy làm sạch strict_v3 phát hiện 11 bản ghi trùng phát sinh sau clipping tuổi ở Diabetes và 19 phép đo huyết áp không dương trong tập NHANES-derived legacy; strict_v3 xử lý hai vấn đề này nhưng chưa được huấn luyện lại mô hình. Kết quả nhấn mạnh rằng độ tin cậy của AI y tế phụ thuộc trước hết vào chất lượng dữ liệu và định nghĩa endpoint, không chỉ vào thuật toán.

**Từ khóa:** Bất định dự báo; Bệnh tim mạch; Đái tháo đường; Đánh giá mô hình; Học máy y tế; Kiểm toán dữ liệu; Tăng huyết áp.

## 1. Giới thiệu

Chỉ số ROC-AUC cao không tự chứng minh nhãn mục tiêu phản ánh đúng khái niệm bệnh, xác suất dự báo đã được hiệu chuẩn, hoặc mô hình có thể chuyển giao sang quần thể và môi trường lâm sàng khác. Hướng dẫn TRIPOD+AI nhấn mạnh tính minh bạch trong mô tả nguồn dữ liệu, mục tiêu dự báo, phát triển mô hình và quy trình đánh giá [1]. Vì vậy, Y_te_v2 không chỉ hỏi mô hình đạt bao nhiêu điểm mà còn hỏi dữ liệu nào đủ điều kiện diễn giải, mô hình có hơn baseline đơn giản hay không, và kết quả còn đáng tin đến đâu khi kiểm tra bất định, fairness và robustness.

### 1.1. Câu hỏi nghiên cứu

- **RQ1:** Bộ kiểm toán chất lượng và tính hợp lệ nhãn có phát hiện được dữ liệu mà kết quả dự báo không nên diễn giải theo nghĩa lâm sàng hay không?
- **RQ2:** Mô hình được lựa chọn bằng nested CV có tạo ra giá trị tăng thêm so với Majority, Age-only và Age+BMI Logistic Regression hay không?
- **RQ3:** Hiệu năng thay đổi thế nào giữa bộ đặc trưng đầy đủ và bộ đặc trưng sàng lọc ở Cardio và Diabetes?
- **RQ4:** Mức độ tin cậy còn lại ra sao khi đánh giá hiệu chuẩn, tập dự báo conformal, công bằng theo nhóm và độ bền vững?
- **RQ5:** Các giới hạn về nguồn gốc dữ liệu, nhãn, vector đặc trưng trùng và ngoại kiểm cần được công khai ở mức nào?

### 1.2. Đóng góp và ranh giới tuyên bố

Nghiên cứu đóng góp một quy trình kiểm toán dữ liệu và nhãn; giao thức so sánh baseline trên cùng các fold của repeated nested CV; và tổ hợp đánh giá calibration, conformal, fairness, robustness, SHAP. Nghiên cứu **không** tuyên bố xây dựng thiết bị chẩn đoán, không có kiểm chứng lâm sàng tiền cứu và không có cohort ngoại kiểm cùng endpoint.

## 2. Dữ liệu và kiểm toán nguồn

Bốn tập dữ liệu đưa vào pipeline legacy_v2 có tổng cộng **343.986 quan sát** sau làm sạch. Ba bộ Kaggle chưa có đủ hồ sơ tải gốc để xác minh URL, uploader, snapshot, ngày truy cập và license; các trường chưa rõ được giữ là chưa xác minh, không suy đoán từ tên tệp. NHANES-derived bắt nguồn từ package NHANES hai chu kỳ 2009–2010 và 2011–2012; tệp nghiên cứu đã resample và không còn trọng số/biến thiết kế khảo sát, nên không thể xem là mẫu đại diện dân số hoặc ngoại kiểm độc lập của Cardio/Diabetes [4,10].

| Bộ dữ liệu | Tệp nguồn (N × cột) | N legacy_v2 | Nhãn/endpoint | Vai trò và giới hạn nguồn |
|---|---:|---:|---|---|
| Cardio | 70.000 × 13 | 68.699 | `cardio` 0/1; quy tắc tạo nhãn chưa được ghi trong repo | Benchmark hồi cứu; tệp cleaned thiếu lịch sử xử lý đầy đủ |
| Diabetes | 100.000 × 9 | 96.128 | `diabetes` 0/1; có HbA1c và glucose | Nguồn Kaggle chưa xác minh uploader/version/license; chưa rõ quy tắc nhãn và trạng thái đo glucose |
| Hypertension Kaggle | 174.982 × 23 | 174.982 | High/Low | Case study kiểm toán; nhãn không nhất quán với SBP/DBP |
| NHANES-derived | 10.000 × 76 | 4.177 | Nhãn do dự án suy ra từ SBP/DBP | Dữ liệu resample, không survey-weighted; endpoint dẫn xuất không phải chẩn đoán lâm sàng |

### 2.1. Độ nhạy của chính sách làm sạch: legacy_v2 và strict_v3

Để không thay đổi âm thầm các artifact đã công bố, pipeline hiện giữ hai chính sách có phiên bản. `legacy_v2` tái lập cách làm sạch đã sinh ra các chỉ số mô hình hiện hành. `strict_v3` là phân tích độ nhạy mới, không ghi đè tệp nguồn và chưa được dùng để tính lại hiệu năng.

| Bộ dữ liệu | N legacy | N strict | Bản ghi trùng legacy → strict | Thay đổi strict_v3 |
|---|---:|---:|---:|---|
| Cardio | 68.699 | 68.699 | 0 → 0 | Không thay đổi quy tắc hiện hành |
| Diabetes | 96.128 | 96.128 | 11 → 0 | Không clip tuổi nguồn dưới 1 thành 1; loại trùng phát sinh sau biến đổi |
| Hypertension Kaggle | 174.982 | 174.982 | 0 → 0 | Không thay đổi quy tắc hiện hành |
| NHANES-derived | 4.177 | 4.158 | 0 → 0 | Loại SBP/DBP không dương trước khi suy nhãn |

**Diabetes:** dữ liệu raw có 911 hàng tuổi dưới 1 năm. Sau các bộ lọc hiện tại, strict_v3 giữ 910 quan sát tuổi dưới 1 và không ép các giá trị này thành 1. Trong legacy_v2, phép clip tuổi tạo ra 11 bản ghi trùng hoàn toàn sau bước loại trùng ban đầu. Không thể kết luận tuổi dưới 1 là hợp lệ lâm sàng nếu chưa xác minh cohort, nguồn và cách gán nhãn.

**NHANES-derived:** trong 4.177 hàng complete-case legacy có 19 hàng `BPDiaAve = 0`. strict_v3 loại các hàng có `BPSysAve <= 0` hoặc `BPDiaAve <= 0` trước khi suy nhãn, còn 4.158 hàng; tỷ lệ dương tính thay đổi từ 0,3553 xuống 0,3550. Đây là kiểm soát giá trị đo phi sinh lý, không phải xác nhận nhãn lâm sàng.

**Cardio:** raw có 70.000 hàng; tệp `cardio_train_cleaned.csv` có 68.723 hàng, tức 1.277 ID không còn trong tệp cleaned. Đối chiếu các ID chung phát hiện 101 cặp SBP/DBP bị hoán đổi và 7 giá trị SBP âm được đổi sang trị tuyệt đối. Đây là các thay đổi đo được khi so sánh hai tệp; chưa thể khôi phục lý do xử lý, tác giả hoặc quy tắc loại từng dòng nếu thiếu notebook/script tạo tệp cleaned.

### 2.2. Kiểm toán sức khỏe dữ liệu

Dataset Health Score là heuristic nội bộ với trọng số do nhóm nghiên cứu thiết kế, chưa phải thang đo chuẩn hóa quốc tế. Điểm hiện hành: Cardio 100/100; Diabetes 77,5/100; Hypertension Kaggle 65/100; NHANES-derived 66,7/100. Điểm tổng hợp chỉ hỗ trợ rà soát, không thay thế kiểm tra từng thành phần và không hàm ý dữ liệu đã được xác nhận lâm sàng.

### 2.3. Tính hợp lệ nhãn và biến định nghĩa

Hypertension Kaggle có `Systolic_BP` với Cohen’s d = −0,0058, AUC đơn biến định hướng = 0,5017, Mann–Whitney p = 0,2804; `Diastolic_BP` có d = 0,0046, AUC = 0,5013, p = 0,3836. Agreement với quy tắc huyết áp tham chiếu chỉ 0,654 và Cohen’s κ xấp xỉ 0,0005 đối với ACC/AHA 2017; kết quả này chỉ cho thấy nhãn High/Low không thể hiện mối liên hệ kỳ vọng với hai biến huyết áp hiện có. Không đủ căn cứ kết luận cơ chế sinh nhãn là ngẫu nhiên hoặc dữ liệu là tổng hợp. Bộ này chỉ được giữ như case study chất lượng nhãn.

Ở Diabetes, HbA1c và glucose có AUC đơn biến lần lượt khoảng 0,839 và 0,783. Agreement với quy tắc thử nghiệm HbA1c ≥ 6,5% khoảng 0,810 và Cohen’s κ khoảng 0,272. Quy tắc thử nghiệm không phải quy tắc tạo nhãn gốc; nguồn không ghi rõ glucose đo lúc đói hay ngẫu nhiên. Vì vậy, Diabetes Full chủ yếu phản ánh khả năng tái tạo endpoint từ các biến gần định nghĩa, không phải bằng chứng phát hiện sớm.

Với NHANES-derived, nhãn được dự án dẫn xuất theo ACC/AHA 2017: SBP ≥ 130 mmHg hoặc DBP ≥ 80 mmHg [3]. Liên hệ giữa biến đo và nhãn là hệ quả dự kiến của định nghĩa, không phải xác nhận độc lập độ chính xác lâm sàng.

## 3. Phương pháp và kiến trúc đánh giá

Pipeline tiền xử lý được fit bên trong từng fold; lựa chọn mô hình diễn ra ở inner CV và ước lượng hiệu năng lấy từ outer CV. Imputation (điền khuyết) và scaling được đóng trong pipeline để tránh fit thống kê từ fold test.

### 3.1. Hai chế độ đặc trưng

`Full` dùng bộ đặc trưng đầy đủ theo cấu hình. `Screening` loại các biến xét nghiệm/cận lâm sàng để mô phỏng kịch bản sàng lọc. So sánh Full–Screening được thực hiện cho Cardio và Diabetes. Thuật toán gồm Logistic Regression, Random Forest, XGBoost, LightGBM và CatBoost; Hypertension Kaggle sử dụng cấu hình rút gọn không có Random Forest do giới hạn tài nguyên.

### 3.2. Repeated Nested Cross-Validation và baseline

Cấu hình RESEARCH dùng outer CV 5 fold và inner CV 3 fold. Thực hiện 5 repeats cho Cardio Full/Screening, Diabetes Full/Screening và NHANES-derived; Hypertension Kaggle thực hiện 3 repeats. Mô hình được chọn ở inner CV theo ROC-AUC trung bình; outer fold không tham gia lựa chọn. Các baseline được đánh giá ghép cặp trên cùng fold: Majority, Age-only Logistic Regression và Age+BMI Logistic Regression.

Khoảng tin cậy 95% dùng t-interval qua các cặp repeat/fold với hiệu chỉnh phương sai Nadeau–Bengio [2]. Đây là xấp xỉ trong phạm vi cùng dataset, không phải bất định của cohort mới. Chênh AUC được kiểm định ghép cặp và hiệu chỉnh Holm trong từng dataset [9]. Các kết quả DeLong/McNemar cũ trên OOF được giữ ở trạng thái exploratory, không dùng để xác nhận mô hình thắng.

### 3.3. Kiểm tra vector đặc trưng trùng và Group CV

Audit phát hiện vector đặc trưng trùng giữa các fold, nổi bật ở Diabetes Screening (25,52% hàng có vector trùng theo hash chính xác). Dự án so sánh StratifiedKFold với StratifiedGroupKFold theo hash vector đặc trưng ở bốn cấu hình. Số hàng test có feature overlap giảm từ tối đa 335 (Cardio Full), 471 (Cardio Screening), 40 (Diabetes Full) và 5.669 (Diabetes Screening) về 0. Chênh AUC OOF Group CV so với Stratified CV lần lượt khoảng −0,00023; +0,00007; −0,00010; −0,00010.

Đây là grouping theo hash vector đặc trưng chính xác, **không phải** Group CV theo mã bệnh nhân/hộ gia đình. Phương pháp này không loại trừ near-duplicates, phụ thuộc người bệnh, trùng theo định danh hoặc các dạng phụ thuộc khác.

### 3.4. Đánh giá độ tin cậy và giải thích

Calibration được đánh giá bằng Brier, Log Loss, ECE và reliability curve [5]. Split Conformal Prediction chia dữ liệu theo tỷ lệ 60/20/20 cho train/calibration/test; coverage được đo trên test [6]. Tập dự báo có thể là singleton {0}/{1}, uncertain {0,1}, hoặc empty {}; tập rỗng không đồng nghĩa âm tính. Marginal coverage chỉ có bảo đảm dưới giả định exchangeability và không tự động mở rộng sang nhóm dân số hoặc cohort mới.

Fairness được mô tả bằng Demographic Parity Difference, Equal Opportunity Difference (EOD), FPR và PPV theo giới tính/nhóm tuổi tại ngưỡng 0,5. Robustness được đánh giá trên một test split của mô hình đóng băng bằng nhiễu Gaussian, thiếu dữ liệu MCAR, thay đổi từng đặc trưng và dịch chuyển nhân tạo. SHAP mô tả đóng góp của đặc trưng vào dự báo, không chứng minh quan hệ nhân quả [7].

## 4. Kết quả thực nghiệm

### 4.1. Hiệu năng Repeated Nested CV

| Bộ dữ liệu / Track | ROC-AUC [CI 95%] | Average Precision | Brier | ECE | Repeats |
|---|---:|---:|---:|---:|---:|
| Cardio – Full | 0,8016 [0,7976; 0,8056] | 0,7829 | 0,1804 | 0,0094 | 5/5 |
| Cardio – Screening | 0,7908 [0,7863; 0,7953] | 0,7735 | 0,1855 | 0,0097 | 5/5 |
| Diabetes – Full | 0,9787 [0,9774; 0,9800] | 0,8867 | 0,0560 | 0,0861 | 5/5 |
| Diabetes – Screening | 0,8302 [0,8251; 0,8353] | 0,3149 | 0,1753 | 0,2732 | 5/5 |
| Hypertension Kaggle | 0,4990 [0,4944; 0,5035] | 0,7185 | 0,2394 | 0,1755 | 3/3 |
| NHANES-derived | 0,7270 [0,7118; 0,7423] | 0,5491 | 0,2120 | 0,1209 | 5/5 |

Cardio Full và Screening có ROC-AUC gần nhau (chênh 0,0108). Diabetes Full đạt AUC cao nhưng khi loại xét nghiệm gần định nghĩa nhãn, Diabetes Screening giảm còn 0,8302 và ECE tăng lên 0,2732. Hypertension Kaggle có AUC gần 0,5; AP 0,7185 gần tỷ lệ dương 71,9%, vì vậy AP/F1 bề ngoài không bù được khả năng phân biệt kém.

### 4.2. Giá trị tăng thêm so với Age+BMI Logistic Regression

| Cấu hình | AUC Age+BMI | AUC nested-selected | ΔAUC [CI 95%] | p Holm |
|---|---:|---:|---:|---:|
| Cardio – Full | 0,6686 | 0,8016 | +0,1330 [0,1283; 0,1377] | 1,94×10⁻²⁷ |
| Cardio – Screening | 0,6686 | 0,7908 | +0,1222 [0,1178; 0,1266] | 3,99×10⁻²⁷ |
| Diabetes – Full† | 0,8125 | 0,9787 | +0,1662 [0,1619; 0,1706] | 1,51×10⁻³⁰ |
| Diabetes – Screening | 0,8125 | 0,8302 | +0,0177 [0,0161; 0,0194] | 1,77×10⁻¹⁷ |
| Hypertension Kaggle | 0,5010 | 0,4990 | −0,0020 [−0,0082; 0,0042] | 1,000 |
| NHANES-derived | 0,7003 | 0,7270 | +0,0267 [0,0123; 0,0411] | 0,000791 |

Cardio cho thấy mức tăng AUC rõ so với Age+BMI trong bối cảnh dataset này. Diabetes Screening tăng +0,0177: có ý nghĩa thống kê theo giao thức so sánh nhưng hiệu quả tuyệt đối nhỏ. Diabetes Full† không được xem là lợi ích phát hiện sớm do HbA1c/glucose gần định nghĩa nhãn. Hypertension Kaggle không vượt baseline. NHANES-derived chỉ phản ánh cohort đã resample trong nội bộ dự án, không phải ngoại kiểm lâm sàng.

### 4.3. Split Conformal Prediction

| Cấu hình | Coverage [CI 95%] | n test | Singleton | Uncertain {0,1} | Empty {} |
|---|---:|---:|---:|---:|---:|
| Cardio – Full | 90,64% [90,14; 91,12] | 13.740 | 55,8% | 44,2% | 0,0% |
| Cardio – Screening | 90,31% [89,80; 90,80] | 13.740 | 54,5% | 45,5% | 0,0% |
| Diabetes – Full | 89,33% [88,88; 89,76] | 19.226 | 96,6% | 0,0% | 3,4% |
| Diabetes – Screening | 89,92% [89,49; 90,34] | 19.226 | 59,8% | 40,2% | 0,0% |
| NHANES-derived | 88,88% [86,55; 90,93] | 836 | 45,3% | 54,7% | 0,0% |
| Hypertension Kaggle | 89,97% [89,65; 90,28] | 34.997 | 25,8% | 74,2% | 0,0% |

Hypertension Kaggle có 74,2% tập dự báo {0,1}, tức phần lớn trường hợp không nhận được nhãn đơn. Diabetes Full có 3,4% tập rỗng; không được chuyển trạng thái empty thành âm tính. Diabetes Full coverage 89,33%, thấp hơn mức danh nghĩa 90% trên test split này; NHANES-derived 88,88% có CI rộng do n test nhỏ. Không khẳng định các kết quả này đảm bảo coverage cho từng phân nhóm.

### 4.4. Fairness theo nhóm

| Dataset | EOD giới tính | EOD nhóm tuổi | n OOF |
|---|---:|---:|---:|
| Cardio | 0,0062 | 0,3351 | 68.699 |
| Diabetes | 0,0315 | 0,2580 | 96.128 |
| Hypertension Kaggle | 0,0408 | 0,0783 | 174.982 |
| NHANES-derived | 0,0984 | 0,7485 | 4.177 |

Chênh lệch EOD theo tuổi lớn hơn theo giới tính trong các kết quả này, đặc biệt ở NHANES-derived. Đây là phân tích mô tả tại threshold 0,5; cần xem cùng cỡ mẫu, prevalence, phân phối nhóm và khoảng tin cậy. Khoảng cách không tự động chứng minh phân biệt đối xử hoặc khẳng định công bằng.

### 4.5. Robustness và giải thích

Trong kiểm thử Cardio Full trên một test split của mô hình đóng băng, tăng nhiễu Gaussian đến 0,3 SD làm AUC giảm 0,0127; thiếu dữ liệu MCAR 40% làm AUC giảm 0,0508. Dịch chuyển đồng thời các biến số +0,5 SD làm AUC giảm từ 0,8012 xuống 0,7743, mean predicted probability tăng từ 0,4972 lên 0,5893 và Brier tăng từ 0,1801 lên 0,2031. Mô phỏng này không thay thế đánh giá drift thực tế.

SHAP cho thấy Cardio sử dụng các biến như `ap_hi`, `age_years`, cholesterol và `ap_lo`; Diabetes chịu ảnh hưởng mạnh từ HbA1c và glucose, phù hợp với cảnh báo endpoint gần định nghĩa. SHAP mô tả hành vi mô hình, không cho biết thay đổi một biến sẽ gây ra thay đổi kết cục bệnh [7]. Kết quả embedding AutoEncoder chỉ được xem là biểu diễn khám phá; chưa có xác nhận kiểu hình sinh học.

## 5. Thảo luận

Kết quả cho thấy ba tình huống khác nhau. Cardio có mức tăng thêm rõ so với Age+BMI và hiệu năng Full–Screening tương đối gần, nhưng vẫn thiếu hồ sơ nhãn và ngoại kiểm. Diabetes Full có AUC rất cao nhưng không phù hợp để tuyên bố phát hiện sớm; Diabetes Screening là kịch bản thận trọng hơn song hiệu chuẩn còn yếu. Hypertension Kaggle không đạt khả năng phân biệt và không vượt baseline; việc tiếp tục tối ưu mô hình trên endpoint này có nguy cơ tạo ra độ chính xác giả.

Split Conformal bổ sung trạng thái bất định mà AUC không thể hiện. Một hệ thống nghiên cứu cần có quyền trả về “chưa đủ cơ sở để đưa ra nhãn đơn” thay vì ép dự đoán chắc chắn. Tuy nhiên, coverage chỉ là bảo đảm biên dưới các giả định; nó không đồng nghĩa với độ an toàn lâm sàng.

### 5.1. Hạn chế và nguy cơ sai lệch

1. **Provenance:** 3/4 dataset là nguồn Kaggle nhưng URL, uploader, phiên bản, license và ngày truy cập chưa xác minh. Quy trình tạo tệp cleaned Cardio cũng thiếu script/notebook gốc.
2. **Endpoint:** nhãn Cardio chưa có định nghĩa được ghi nhận; Diabetes chưa rõ quy tắc gán nhãn và trạng thái đo glucose; Hypertension Kaggle không nhất quán với SBP/DBP; NHANES-derived dùng endpoint dự án suy từ huyết áp.
3. **Cleaning policy:** các mô hình hiện tại thuộc legacy_v2. strict_v3 chưa có model rerun; chưa thể kết luận hiệu năng thay đổi sau xử lý 11 duplicate Diabetes và 19 phép đo huyết áp không dương ở NHANES-derived.
4. **External validity:** không có locked test hoặc cohort ngoại kiểm cùng endpoint. NHANES-derived không phải ngoại kiểm của Cardio/Diabetes vì khác quần thể, endpoint, thời gian và thiết kế lấy mẫu.
5. **Statistical inference:** Nadeau–Bengio là xấp xỉ trên fold/repeat từ cùng tập dữ liệu, không thay thế dữ liệu độc lập. Holm được áp dụng trong từng dataset, không hiệu chỉnh xuyên mọi dataset.
6. **Group CV:** grouping hiện tại theo hash vector đặc trưng chính xác, không phải patient-level grouping; chưa giải quyết near-duplicates hoặc phụ thuộc theo cá nhân/hộ gia đình.
7. **Fairness/robustness:** fairness dựa trên OOF tại ngưỡng 0,5; robustness mô phỏng trên một test split. Cả hai không thay thế kiểm chứng trên quần thể triển khai.
8. **Diễn giải:** SHAP, recourse, composite risk và embedding không phải bằng chứng nhân quả hay chỉ định điều trị.
9. **Software validation:** 42 regression tests trọng tâm của revision này đã đạt. Bộ kiểm thử 226 passed là kết quả lịch sử của phát hành 28/11/2026; lần chạy lại trong môi trường hiện tại dừng ở phụ thuộc Cleanlab chưa cài đặt, nên không tuyên bố đã tái xác nhận 226 test trong môi trường mới.

### 5.2. Lộ trình bắt buộc trước khi nộp

- Xác minh URL, uploader, phiên bản, ngày truy cập, license và quy tắc gán nhãn của các dataset Kaggle; bổ sung script/notebook tạo tệp Cardio cleaned.
- Chạy lại toàn bộ Repeated Nested CV theo strict_v3 cho sáu cấu hình; lưu model, prediction, config và hash theo thư mục riêng.
- Sau khi có model strict_v3, chạy lại calibration, conformal, fairness, robustness, SHAP và so sánh trực tiếp legacy_v2–strict_v3 trên cùng giao thức.
- Bổ sung locked test độc lập và cohort ngoại kiểm có cùng định nghĩa endpoint cho từng bệnh nếu có dữ liệu phù hợp.
- Báo cáo subgroup prevalence, cỡ nhóm, sensitivity/specificity và khoảng tin cậy; không tối ưu threshold trên test set.
- Hoàn thiện manifest môi trường, tài liệu tham khảo, tên/email tác giả, thông tin hướng dẫn/tài trợ và rà soát định dạng theo mẫu AIESI.

## 6. Kết luận

Y_te_v2 đóng góp một quy trình học máy y tế đa bộ dữ liệu có kiểm toán chất lượng và nhãn, so sánh baseline, đánh giá bất định và phân tích fairness/robustness. Kết quả Cardio cho thấy giá trị tăng thêm so với Age+BMI trong dataset nghiên cứu; Diabetes cho thấy AUC cao có thể phụ thuộc vào biến gần định nghĩa nhãn; Hypertension Kaggle cho thấy mô hình phức tạp không thể khắc phục endpoint không nhất quán. Revision V3 thêm `strict_v3` để kiểm soát hai vấn đề làm sạch đã đo được, nhưng hiệu năng strict_v3 chưa được xác lập do chưa huấn luyện lại. Kết luận trung tâm là: độ tin cậy của AI y tế bắt đầu từ dữ liệu, endpoint và giao thức kiểm chứng, không bắt đầu từ thuật toán có ROC-AUC cao nhất.

**Phạm vi sử dụng:** Y_te_v2 là nguyên mẫu nghiên cứu. Không sử dụng để chẩn đoán, kê đơn, phân tầng điều trị hoặc thay thế đánh giá của nhân viên y tế.

## Tài liệu tham khảo

[1] G. S. Collins, K. G. M. Moons, P. Dhiman, et al., “TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods,” *BMJ*, vol. 385, e078378, 2024, doi: 10.1136/bmj-2023-078378.

[2] C. Nadeau and Y. Bengio, “Inference for the generalization error,” *Machine Learning*, vol. 52, pp. 239–281, 2003, doi: 10.1023/A:1024068626366.

[3] P. K. Whelton, R. M. Carey, W. S. Aronow, et al., “2017 ACC/AHA guideline for the prevention, detection, evaluation, and management of high blood pressure in adults,” *Hypertension*, vol. 71, no. 6, pp. e13–e115, 2018, doi: 10.1161/HYP.0000000000000065.

[4] R. Pruim, N. J. Horton, and D. Kaplan, *NHANES: Data from the US National Health and Nutrition Examination Study*, R package, 2023. Available: https://cran.r-project.org/package=NHANES.

[5] B. Van Calster, D. J. McLernon, M. van Smeden, L. Wynants, and E. W. Steyerberg, “Calibration: the Achilles heel of predictive analytics,” *BMC Medicine*, vol. 17, art. 230, 2019, doi: 10.1186/s12916-019-1466-7.

[6] V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*, 1st ed. New York: Springer, 2005, doi: 10.1007/b106715.

[7] S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in *Advances in Neural Information Processing Systems 30*, 2017, pp. 4765–4774.

[8] J. Cohen, “A coefficient of agreement for nominal scales,” *Educational and Psychological Measurement*, vol. 20, no. 1, pp. 37–46, 1960, doi: 10.1177/001316446002000104.

[9] S. Holm, “A simple sequentially rejective multiple test procedure,” *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[10] Centers for Disease Control and Prevention, National Center for Health Statistics, “Guidelines for high quality analyses of NHANES data.” Available: https://wwwn.cdc.gov/Nchs/Nhanes/QualityAnalysesGuidelines.aspx (accessed 29 Nov. 2026).

## Truy nguyên kết quả

- Model metrics: `reports/results/results_tables.md`, `reports/results/model_metrics.json`, `reports/experiments/repeated_nested_cv/research/*/summary.json`.
- Conformal: `reports/results/conformal_results.json`, `reports/experiments/split_conformal/`.
- Data quality/label validity: `reports/data_quality_report.json`, `reports/experiments/label_validity/`.
- Group CV/fairness/robustness: `reports/experiments/group_cv/summary.json`, `reports/experiments/fairness_extended/`, `reports/experiments/robustness_extended/`.
- Cleaning policy audit: `reports/revision_v4/data_integrity_audit.json` and `reports/revision_v4/DATA_INTEGRITY_AUDIT.md`.
- Model/conformal/fairness/robustness artifacts hiện tại đều là `legacy_v2`; `strict_v3` mới là sensitivity audit.
