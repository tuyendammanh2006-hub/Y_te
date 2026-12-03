# METHODOLOGY (REVISED V2)

Tài liệu này mô tả phương pháp của đợt revision V2. Mọi con số kết quả nằm trong `reports/results/` và `reports/STATISTICAL_VALIDATION.md`; tài liệu này không chứa kết quả.

## 1. Câu hỏi nghiên cứu và thí nghiệm tương ứng
| RQ | Câu hỏi | Thí nghiệm / artifact |
|---|---|---|
| RQ1 | Đánh giá chất lượng dữ liệu có phát hiện được dataset có nhãn không đáng tin trước khi huấn luyện? | `src/label_validity_extended.py` → `reports/experiments/label_validity/`; `label_noise_experiment` (mức dataset) |
| RQ2 | Nhiễu nhãn ảnh hưởng thế nào đến hiệu năng mô hình và các chỉ báo chất lượng? | `src/label_noise_experiment.py` (`model_impact.csv`, `results.csv`) |
| RQ3 | Khung đánh giá có thêm giá trị ngoài kiểm tra chất lượng truyền thống? | `src/health_score_analysis.py` (ablation, sensitivity) |
| RQ4 | Hiệu năng khác nhau thế nào giữa đặc trưng chẩn đoán đầy đủ và đặc trưng sàng lọc? | `repeated_nested_cv` Track `full` vs `screening` (Diabetes, Cardio) |
| RQ5 | Ước lượng hiệu năng vững đến đâu qua nested CV lặp và đánh giá độc lập? | `repeated_nested_cv` + `split_conformal` (test độc lập trong cùng dataset). **Không có cohort độc lập thật**: NHANES là endpoint/quần thể khác, không phải ngoại kiểm của cùng bài toán. |

## 2. Đánh giá hiệu năng
- **Repeated Nested Stratified CV** (`src/repeated_nested_cv.py`): outer 5 × inner 3; mỗi repeat dùng seed `42 + 1000·r`. Preprocessor fit lại trong từng fold; chọn thuật toán bằng ROC-AUC trung bình của inner CV chỉ trên outer-train; mọi thuật toán và 3 baseline (Majority, Age-only LR, Age+BMI LR) cũng được fit trên outer-train để so sánh ghép cặp. Mỗi quan sát nhận đúng một dự đoán từ mô hình không huấn luyện trên nó trong từng repeat.
- **Chỉ số:** ROC-AUC, Average Precision, Brier, Log Loss, F1, Sensitivity, Specificity (ngưỡng 0.5, không tối ưu), ECE (10 bin), calibration slope/intercept.
- **Độ bất định:** CI 95% t-interval cho trung bình theo (repeat, fold) với phương sai hiệu chỉnh Nadeau–Bengio `(1/J + n_test/n_train)·s²`. SD giữa các repeat chỉ để tham khảo, không phải sai số chuẩn.
- **Bootstrap OOF cũ** được giữ nhưng đổi tên **Conditional OOF Bootstrap CI** (có điều kiện trên một bộ dự đoán OOF; không phản ánh biến thiên chia fold/chọn mô hình/huấn luyện).
- **Hai chế độ:** `quick` (kiểm thử chức năng, không vào bảng chính thức) và `research` (kết quả chính thức). Cấu hình khai báo trước trong `src/repeated_nested_cv.py` (`MODES`, `RESEARCH_OVERRIDES`).

## 3. So sánh mô hình
- Cặp được định nghĩa **trước** khi chạy: mỗi mô hình phức tạp (RandomForest, XGBoost, LightGBM, CatBoost) so với LogisticRegression. So sánh nested-selected với baseline đơn giản cũng định nghĩa trước.
- Kiểm định: t hiệu chỉnh Nadeau–Bengio trên ΔAUC ghép cặp theo (repeat, fold); hiệu chỉnh Holm trong từng dataset; báo cáo ΔAUC, CI, Cohen's d_z, p thô và p Holm.
- DeLong/McNemar (`src/stat_tests.py`) chỉ dùng cho xác nhận trên locked test độc lập (chưa có). Kết quả OOF cũ nằm ở nhóm EXPLORATORY.

## 4. Conformal
Split Conformal (`src/split_conformal.py`): chia phân tầng 60/20/20 train/calibration/test; chọn thuật toán bằng inner CV chỉ trên train; q_hat = phần tử thứ ⌈(n+1)(1−α)⌉ của score `1 − p̂(y)` trên calibration (=+∞ nếu vượt n); mô hình đóng băng, không refit; đo coverage, kích thước tập, singleton/uncertain/empty trên test; coverage theo lớp được báo cáo riêng vì không được đảm bảo. Kiểm tra calibration-vs-test bằng domain-classifier AUC và KS (chỉ bác bỏ được, không chứng minh exchangeability). Lặp 20 lần chia ngẫu nhiên để xem biến thiên coverage.

## 5. Chất lượng dữ liệu và nhãn
- **Provenance:** `data/raw/DATA_PROVENANCE.md`, `PROVENANCE_GAP_TABLE.md`, `provenance_registry.json`. Trường không có bằng chứng ghi `UNVERIFIED SOURCE METADATA`.
- **Label validity mở rộng:** Cohen's d + CI (Hedges–Olkin), Mann–Whitney U, AUC đơn biến + CI (DeLong), KS, label–feature consistency với quy tắc lâm sàng chuẩn (agreement, κ), sensitivity theo ngưỡng, loại giá trị phi sinh lý, phân tích nhóm con (giới tính, tuổi, quốc gia nếu có).
- **Controlled Label Noise:** 4 dạng nhiễu × 6 mức × 10 seed × 3 dataset; bản sao nhãn, dữ liệu gốc không bị sửa; ngưỡng detector cố định; detector dataset-level (Label Validity) và instance-level (confident-learning-style) được đánh giá tách biệt với hiệu năng mô hình (`model_impact.csv`: huấn luyện trên nhãn nhiễu, đánh giá trên nhãn sạch).
- **Health Score:** không đổi trọng số/ngưỡng gốc; ablation (bỏ từng thành phần, chỉ từng chỉ báo, "Traditional only") và sensitivity (trọng số ×U(0.5,1.5), lưới ngưỡng d/AUC).

## 6. Calibration, Fairness, Robustness
- Calibration: số liệu trên nested outer OOF; hiệu chuẩn lại (Platt/Isotonic) fit **chỉ trên calibration split**, đánh giá trên test; không áp vào mô hình triển khai.
- Fairness (`src/fairness_extended.py`): TPR, FPR, PPV, selection rate, DPD, EOD, equalized-odds gap theo giới tính và nhóm tuổi; ngưỡng 0.5 cố định, không điều chỉnh để làm đẹp chỉ số; CI bootstrap chỉ có điều kiện trên OOF.
- Robustness (`src/robustness_extended.py`): chạy trên **test độc lập của mô hình đóng băng**; tách random noise, missingness MCAR, perturbation từng biến, dịch chuyển mô phỏng; không đồng nhất với data drift thực tế.

## 7. Single Source of Truth
`src/reporting/results_loader.py` gom artifact vào `reports/results/*.json` (mỗi bản ghi có dataset, model, track, experiment, seed, split, metric, estimate, CI, nguồn, SHA256, timestamp, mode, status). `validation.py` phát hiện STALE/MISSING, trộn QUICK vào official, tuyên bố vượt bằng chứng và số liệu cũ không khớp. `report_generator.py` sinh bảng và khối "AUTO-GENERATED" trong các báo cáo. Phân loại: current_official / historical / exploratory / rejected / quick_mode.

## 8. Điều không được làm trong nghiên cứu này
Không tuyên bố kiểm chứng lâm sàng; không coi SHAP hay Actionable Recourse là bằng chứng nhân quả/can thiệp; không coi NHANES-derived là clinical validation; không dùng AUC Track B (có HbA1c, glucose) để nói về phát hiện sớm; không dùng Hypertension Kaggle như mô hình ứng dụng.
