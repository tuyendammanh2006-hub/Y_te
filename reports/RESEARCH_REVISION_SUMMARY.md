# RESEARCH REVISION SUMMARY (revision V2)

Tự sinh từ `reports/results/` (2026-11-22T12:27:32Z) bởi `src/reporting/narrative.py`. Mọi con số truy được tới artifact trong `reports/experiments/`. Đây là research prototype, không phải hệ thống chẩn đoán y khoa.

## Tiêu đề bài báo đề xuất
*A Data-Quality-Aware Machine Learning Framework for Multi-Disease Risk Screening: Label Validity Assessment, Nested Cross-Validation, and Independent Dataset Evaluation.* (Lưu ý: 'Independent Dataset Evaluation' hiện chỉ gồm split độc lập trong cùng dataset; chưa có cohort ngoại kiểm thật.)

## Kết quả hiện hành
| Dataset | Track | ROC-AUC [CI 95% hiệu chỉnh] | Avg Precision | Brier | Log Loss | F1 | Sens | Spec | ECE | Cal. slope | Repeats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cardio | full | 0.8016 [0.7976, 0.8056] | 0.7829 | 0.1804 | 0.5408 | 0.7224 | 0.6972 | 0.7716 | 0.0094 | 0.9880 | 5/5 |
| diabetes | full | 0.9787 [0.9774, 0.9800] | 0.8867 | 0.0560 | 0.1647 | 0.6381 | 0.9131 | 0.9082 | 0.0861 | 0.9861 | 5/5 |
| diabetes | screening | 0.8302 [0.8251, 0.8353] | 0.3149 | 0.1753 | 0.5146 | 0.3366 | 0.7913 | 0.7183 | 0.2732 | 0.9447 | 5/5 |
| hypertension | full | 0.4990 [0.4944, 0.5035] | 0.7185 | 0.2394 | 0.6715 | 0.6708 | 0.6483 | 0.3502 | 0.1755 | -0.0549 | 3/3 |
| hypertension_nhanes | full | 0.7270 [0.7118, 0.7423] | 0.5491 | 0.2120 | 0.6121 | 0.5924 | 0.6844 | 0.6552 | 0.1209 | 0.9414 | 5/5 |

## Câu hỏi nghiên cứu

### RQ1 — Đánh giá chất lượng dữ liệu có phát hiện nhãn không đáng tin trước khi huấn luyện?

- **Hypertension Kaggle:** AUC đơn biến của SBP = 0.4983 (CI 95% [0.4953, 0.5014]) và DBP = 0.5013 ([0.4983, 0.5043]); Cohen d của SBP = -0.0058 ([-0.0162, 0.0047]). So với quy tắc ACC/AHA: agreement 0.654, κ = 0.000. AUC đơn biến cao nhất của BẤT KỲ biến số nào = 0.5026. Bằng chứng này nhất quán với việc nhãn không liên hệ với các biến cốt lõi của bộ dữ liệu; nó **không** chứng minh nhãn được sinh ngẫu nhiên hoàn toàn và không xác định được nguồn gốc dữ liệu.
- **Diabetes:** nhãn khớp quy tắc 'HbA1c>=6.5' ở mức agreement 0.810, κ = 0.272 (nhãn không trùng quy tắc chuẩn; nguyên nhân chưa xác minh).
- **Phát hiện nhiễu có chủ đích:** tỉ lệ lần chạy bị Label Validity gắn cờ (ρ = mức nhiễu danh nghĩa):

| Dataset | Dạng nhiễu | ρ=0 (báo động giả) | ρ=20% | ρ=30% | ρ=40% |
|---|---|---|---|---|---|
| hypertension_nhanes | symmetric | 0.00 | 0.00 | 0.00 | 1.00 |
| hypertension_nhanes | random_flip | 0.00 | 0.00 | 0.00 | 0.90 |
| hypertension_nhanes | feature_dependent | 0.00 | 0.00 | 0.00 | 0.30 |
| hypertension_nhanes | class_dependent | 0.00 | 0.00 | 0.00 | 0.00 |
| cardio | symmetric | 0.00 | 0.00 | 1.00 | 1.00 |
| cardio | random_flip | 0.00 | 0.00 | 1.00 | 1.00 |
| cardio | feature_dependent | 0.00 | 0.00 | 0.70 | 1.00 |
| cardio | class_dependent | 0.00 | 0.00 | 0.00 | 0.00 |
| diabetes | symmetric | 0.00 | 0.00 | 0.20 | 1.00 |
| diabetes | random_flip | 0.00 | 0.00 | 0.10 | 1.00 |
| diabetes | feature_dependent | 0.00 | 0.00 | 0.00 | 0.00 |
| diabetes | class_dependent | 0.00 | 0.00 | 0.00 | 0.00 |

Kết luận: detector mức dataset là **bộ phát hiện thô** (không có báo động giả ở ρ=0 trong thí nghiệm này, nhưng chỉ gắn cờ khi nhiễu đủ lớn; nhiễu phụ thuộc lớp hầu như không bị phát hiện). Trả lời RQ1: có, với trường hợp 'nhãn mất liên hệ với biến định nghĩa' (Hypertension Kaggle), nhưng **không** với nhiễu nhãn mức thấp/vừa.

### RQ2 — Nhiễu nhãn ảnh hưởng thế nào đến hiệu năng mô hình và chỉ báo chất lượng?

Huấn luyện trên nhãn nhiễu, đánh giá trên nhãn gốc (LightGBM, 3-fold, nhiễu đối xứng; mean qua 3 seed):

| Dataset | ρ=0 | ρ=10% | ρ=20% | ρ=30% | ρ=40% |
|---|---|---|---|---|---|
| hypertension_nhanes | 0.698 | 0.672 | 0.639 | 0.587 | 0.553 |
| cardio | 0.800 | 0.797 | 0.792 | 0.782 | 0.744 |
| diabetes | 0.978 | 0.971 | 0.959 | 0.945 | 0.898 |

Detector mức từng mẫu (confident-learning-style, ρ=20% đối xứng):

| Dataset | Precision | Recall | Specificity | F1 | ROC-AUC | Tỉ lệ gắn cờ ở dữ liệu gốc (ρ=0) |
|---|---|---|---|---|---|---|
| hypertension_nhanes | 0.433 | 0.983 | 0.681 | 0.601 | 0.970 | 0.285 |
| cardio | 0.358 | 0.785 | 0.649 | 0.492 | 0.776 | 0.362 |
| diabetes | 0.316 | 0.792 | 0.572 | 0.451 | 0.981 | 0.265 |

Hiệu năng suy giảm chậm ở nhiễu thấp và nhanh khi nhiễu cao; detector mức mẫu có recall cao nhưng precision thấp và gắn cờ một phần lớn hàng của dữ liệu gốc, nên chỉ phù hợp để **ưu tiên rà soát**, không để tự động loại mẫu.

### RQ3 — Khung đánh giá có giá trị ngoài kiểm tra chất lượng truyền thống?

Discrimination AUC (tách dữ liệu nhiễu đối xứng khỏi dữ liệu sạch bằng 100 − Health Score; 0.5 = không phân biệt): Full = 0.567; Traditional only = 0.400; Without Label Validity = 0.422; Label Validity only = 0.633.
Trên dữ liệu thật, điểm Hypertension Kaggle = 65.0 (Full) so với 86.7 khi bỏ Label Validity: thành phần này làm điểm tụt 21.7 điểm cho bộ dữ liệu này (các kiểm tra truyền thống không phản ánh vấn đề nhãn).
Lưu ý: nhiễu đối xứng làm tỉ lệ lớp tiến về cân bằng nên check Class Balance có thể làm điểm **tăng** (Diabetes), khiến nhóm 'truyền thống' phân biệt dưới 0.5. Health Score là heuristic với trọng số chủ quan; kết luận chỉ áp dụng cho 3 dataset và nhiễu nhân tạo ở đây.

### RQ4 — Đặc trưng chẩn đoán đầy đủ so với sàng lọc

| Dataset | Track | Repeated Nested CV (hiện hành) ROC-AUC [CI] | Nested 1 lần (lịch sử) |
|---|---|---|---|
| diabetes | full | 0.9787 [0.9774, 0.9800] | 0.9787 |
| diabetes | screening | 0.8302 [0.8251, 0.8353] | 0.8299 |
| cardio | full | 0.8016 [0.7976, 0.8056] | 0.8014 |
| cardio | screening | NOT COMPLETED | 0.7905 |

AUC của Diabetes Track B (có HbA1c, glucose — gần với định nghĩa nhãn) **không** được dùng để nói về phát hiện sớm; Track A (sàng lọc) cho mức hiệu năng thực tế hơn cho mục đích sàng lọc. Lý do giảm AUC khi bỏ HbA1c/glucose khớp với việc hai biến này mang phần lớn thông tin định nghĩa nhãn — đây là diễn giải hợp lý, không phải kết luận nhân quả.

### RQ5 — Độ vững của ước lượng qua nested CV và đánh giá độc lập

| Dataset | ROC-AUC [CI hiệu chỉnh Nadeau–Bengio] | SD giữa repeat (pooled) | Nửa độ rộng CI |
|---|---|---|---|
| cardio | 0.8016 [0.7976, 0.8056] | 0.00018 | 0.0040 |
| diabetes | 0.9787 [0.9774, 0.9800] | 0.00005 | 0.0013 |
| hypertension | 0.4990 [0.4944, 0.5035] | 0.00098 | 0.0046 |
| hypertension_nhanes | 0.7270 [0.7118, 0.7423] | 0.00161 | 0.0153 |

SD giữa các repeat nhỏ hơn nhiều nửa độ rộng CI hiệu chỉnh: các repeat dùng chung dữ liệu nên SD này **đánh giá thấp** độ bất định và không được báo cáo như sai số chuẩn.

Split Conformal trên test độc lập (một lần chia mỗi bài toán):

| Tag | Thuật toán | Target | q_hat | Calibration cov. | Independent-test cov. [CP 95%] | n_test | Mean set size | Singleton | Uncertain {0,1} | Empty {} | Cov. lớp dương | Cov. lớp âm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cardio_screening | CatBoost | 0.90 | 0.7085 | 0.9001 | 0.9017 [0.8966, 0.9066] | 13,740 | 1.448 | 0.552 | 0.448 | 0.000 | 0.894 | 0.909 |
| cardio | CatBoost | 0.90 | 0.7239 | 0.9001 | 0.9059 [0.9009, 0.9107] | 13,740 | 1.440 | 0.560 | 0.440 | 0.000 | 0.905 | 0.906 |
| diabetes_screening | LogisticRegression | 0.90 | 0.7156 | 0.9001 | 0.8992 [0.8949, 0.9034] | 19,226 | 1.402 | 0.598 | 0.402 | 0.000 | 0.927 | 0.896 |
| diabetes | CatBoost | 0.90 | 0.4457 | 0.9001 | 0.8944 [0.8899, 0.8987] | 19,226 | 0.967 | 0.967 | 0.000 | 0.033 | 0.874 | 0.896 |
| hypertension_nhanes | LogisticRegression | 0.90 | 0.6937 | 0.9019 | 0.8888 [0.8655, 0.9093] | 836 | 1.547 | 0.453 | 0.547 | 0.000 | 0.926 | 0.868 |
| hypertension | LightGBM | 0.90 | 0.5472 | 0.9000 | 0.8997 [0.8965, 0.9028] | 34,997 | 1.742 | 0.258 | 0.742 | 0.000 | 0.935 | 0.810 |

Coverage trên test độc lập có CI Clopper–Pearson chứa mục tiêu ở: cardio_screening, diabetes_screening, hypertension_nhanes, hypertension; CI KHÔNG chứa mục tiêu ở: cardio, diabetes (một lần chia mỗi bài toán). Coverage theo lớp thấp nhất: 0.810 (lớp negative, hypertension) — coverage theo lớp không được đảm bảo.
NHANES **không** phải ngoại kiểm của các dataset còn lại (endpoint dẫn xuất, quần thể khác); vì vậy chưa có đánh giá cohort độc lập đúng nghĩa.

## Thảo luận (giả thuyết nào đã kiểm chứng, giả thuyết nào chưa)

- **Cardio** (AUC 0.8016 [0.7976, 0.8056]): hiệu năng trung bình khá, các mô hình cây hơn LogisticRegression chỉ một khoảng nhỏ (xem bảng so sánh ghép cặp) và vượt xa baseline Age-only/Age+BMI. Giả thuyết (CHƯA kiểm chứng): tín hiệu chủ yếu đến từ huyết áp, tuổi, cholesterol; các đặc trưng tự khai báo nhiễu nên trần hiệu năng thấp. Bản cleaned có can thiệp giá trị chưa được tài liệu hoá (101 cặp huyết áp bị đảo) nên cần thận trọng.
- **Diabetes Full** (AUC 0.9787 [0.9774, 0.9800]): cao vì HbA1c và glucose gần với định nghĩa chẩn đoán; không phải năng lực dự đoán sớm. Xác suất không hiệu chuẩn (class_weight), ECE cao trước khi hiệu chuẩn lại.
- **Diabetes Screening:** AUC thấp hơn rõ khi bỏ biến xét nghiệm (bảng RQ4), phù hợp với giả thuyết ở trên.
- **Hypertension Kaggle:** gần ngẫu nhiên trên mọi mô hình; thí nghiệm nhãn/biến cốt lõi nhất quán với việc nhãn không liên hệ với dữ liệu — dùng như case study chất lượng dữ liệu, không như mô hình ứng dụng.
- **Vai trò NHANES:** endpoint dẫn xuất từ huyết áp đo được, ngoại trừ chính biến định nghĩa; hiệu năng khiêm tốn và LogisticRegression không kém các mô hình cây; không phải kiểm chứng lâm sàng.
- **Tác động chất lượng nhãn:** xem RQ1–RQ3; chất lượng nhãn kém làm hiệu năng giảm nhưng chỉ bị phát hiện khi nhiễu lớn.
- **Fairness:** chênh lệch theo nhóm tuổi lớn hơn nhiều chênh lệch theo giới tính ở các dataset có tuổi là yếu tố nguy cơ mạnh; điều này phản ánh khác biệt tỉ lệ nền và không thể đồng thời thoả mọi tiêu chí công bằng (xem `reports/results/fairness_results.json`).
- **Khái quát hoá:** giới hạn bởi một cohort/dataset mỗi bài toán, nguồn Kaggle chưa xác minh; cần cohort ngoại kiểm có cùng định nghĩa endpoint.

## Kiểm thử
- pytest: **222 passed**, 0 failed, 0 skipped, thời gian 63.7s
- Môi trường: Python 3.12.3; Linux-6.18.44-fc-v726-x86_64-with-glibc2.39
- compileall: OK
- Thời điểm: 2026-11-22T12:27:31Z
