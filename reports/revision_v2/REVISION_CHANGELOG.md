# REVISION CHANGELOG (revision V2)

Tự sinh từ `reports/results/` (2026-11-22T12:27:32Z).

## Lỗi/rủi ro phương pháp đã xử lý

| # | Vấn đề | Cách xử lý | Trạng thái |
|---|---|---|---|
| B1 | Bootstrap CI trên OOF bị diễn giải như độ bất định của quy trình | Đổi tên Conditional OOF Bootstrap CI + giới hạn; thêm Repeated Nested CV với CI Nadeau–Bengio | Đã xử lý (cấu hình RESEARCH, xem bảng trạng thái) |
| B2 | Conformal tính q_hat và coverage trên cùng dữ liệu | Split Conformal train/calibration/test; kết quả cũ giữ ở EXPLORATORY | Đã xử lý |
| B3 | Dashboard áp q_hat của OOF lên mô hình refit 100% | Dashboard dùng mô hình ĐÓNG BĂNG + q_hat riêng; phân biệt Prediction Probability/Set | Đã xử lý |
| B4 | Chọn cặp mô hình từ OOF rồi kiểm định DeLong/McNemar | Cặp định nghĩa trước + Nadeau–Bengio + Holm; DeLong/McNemar cũ → EXPLORATORY; DeLong/McNemar mới chỉ cho locked test | Đã xử lý (chưa có locked test để chạy xác nhận) |
| B5 | N_TESTS hardcode cho Bonferroni | Holm theo family định nghĩa trước | Đã xử lý ở thí nghiệm mới; hằng số cũ còn trong kết quả lịch sử |
| B7 | Health Score chưa có sensitivity/ablation | `health_score_analysis.py` | Đã thực hiện (phạm vi 3 dataset, nhiễu nhân tạo) |
| B9 | Tuyên bố vượt bằng chứng (SHAP, recourse, composite, embedding) | EVIDENCE_LIMITS + cảnh báo Dashboard; đánh giá embedding | Đã xử lý ở mức ngôn ngữ/cảnh báo |
| — | Báo cáo/README không đồng bộ (vd. README 0.4993 vs metadata 0.4990; VERIFICATION_STATUS 125 vs 128 test) | SSOT + `validation.py` cảnh báo số cũ không khớp; khối AUTO-GENERATED; số cũ giữ lại HISTORICAL | Một phần: văn bản cũ chưa viết lại từng câu |

## File đã sửa

- `src/advanced_evaluation.py` — bootstrap_auc_ci đổi nhãn 'Conditional OOF Bootstrap CI' + giới hạn diễn giải; DeLong/McNemar OOF gắn EXPLORATORY
- `app/main.py` — Prediction Set (Split Conformal) tách khỏi xác suất; coverage mục tiêu/calibration/test độc lập; empty ≠ negative; nhãn EXPLORATORY; mục 3.4b Repeated CV; Label Validity/Label Noise/Health Score; Fairness/Robustness/Calibration mở rộng; cảnh báo 'research prototype'; giới hạn SHAP/Recourse/Composite/Embedding
- `src/recourse.py, src/composite_risk.py, src/embedding.py, src/explain.py` — thêm EVIDENCE_LIMITS (counterfactual không phải bằng chứng can thiệp; giả định độc lập của composite; embedding chưa có kiểm chứng sinh học; SHAP không phải nhân quả)
- `data/raw/DATA_PROVENANCE.md` — bảng provenance theo dataset, UNVERIFIED SOURCE METADATA, lineage Cardio raw→cleaned, lưu ý NHANES
- `README.md, reports/final_report.md, project_evaluation.md, DEFENSE_READINESS.md, VERIFICATION_STATUS.md, reports/model_cards/*.md` — chèn khối AUTO-GENERATED (từ reports/results/); nội dung cũ giữ nguyên và được coi là HISTORICAL
- `requirements.txt` — thêm matplotlib (ghim cũ giữ nguyên)

## File mới

- src/eval_metrics.py, src/stat_tests.py (DeLong, McNemar, Nadeau–Bengio, Holm, CI hiệu chỉnh)
- src/repeated_nested_cv.py (Repeated Nested CV, baseline, checkpoint/resume, QUICK/RESEARCH)
- src/split_conformal.py (Split Conformal + FrozenConformalPredictor)
- src/label_validity_extended.py, src/label_noise_experiment.py, src/health_score_analysis.py
- src/fairness_extended.py, src/robustness_extended.py, src/calibration_extended.py, src/embedding_evaluation.py, src/leakage_audit.py
- src/reporting/{results_loader,report_generator,validation,narrative}.py (Single Source of Truth)
- src/revision_tools/{make_inventory,build_provenance}.py
- tests/test_{stat_tests,repeated_nested_cv,split_conformal,label_noise_experiment,leakage_prevention,data_integrity_v2,reporting_ssot,dashboard_v2}.py
- data/raw/{PROVENANCE_GAP_TABLE.md,provenance_registry.json}; models/conformal/*
- reports/{METHODOLOGY_REVISED,STATISTICAL_VALIDATION,THREATS_TO_VALIDITY,REPRODUCIBILITY_GUIDE,RESEARCH_REVISION_SUMMARY}.md; reports/results/*; reports/experiments/*; reports/revision_v2/*
- requirements-revision-v2.txt

## Thí nghiệm đã chạy / chưa chạy

| Thí nghiệm | Dataset / Track | Trạng thái | Repeats |
|---|---|---|---|
| Repeated Nested CV (research) | cardio / full | COMPLETE | 5/5 |
| Repeated Nested CV (research) | diabetes / full | COMPLETE | 5/5 |
| Repeated Nested CV (research) | diabetes / screening | COMPLETE | 5/5 |
| Repeated Nested CV (research) | hypertension / full | COMPLETE | 3/3 |
| Repeated Nested CV (research) | hypertension_nhanes / full | COMPLETE | 5/5 |
| Repeated Nested CV (research) | cardio / screening | NOT COMPLETED | 0 |

Đã chạy (một lần mỗi cấu hình): Split Conformal (6 bài toán, test độc lập), Label validity mở rộng (4 dataset), Controlled Label Noise (3 dataset × 4 dạng × 6 mức × 10 seed; model impact 3 seed), Health Score sensitivity/ablation, Fairness/Calibration/Robustness mở rộng, Embedding evaluation, Leakage audit.

**Chưa chạy / chưa hoàn thành:** cấu hình 'full' tối đa (nhiều repeat hơn, RandomForest trên Hypertension Kaggle); DeLong/McNemar xác nhận trên locked test (không có locked test); Group CV; kiểm chứng độc lập về độ bao phủ thực tế của CI hiệu chỉnh; kiểm tra giải nén/chạy trên máy khác; kiểm tra Dashboard bằng trình duyệt thật; xác minh nguồn gốc dataset Kaggle.

## Kết quả trước / sau (so sánh hợp lệ: cùng dữ liệu, khác cách ước lượng độ bất định)

| Dataset | Track | TRƯỚC: nested 1 lần, AUC pooled (lịch sử) | TRƯỚC: Conditional OOF bootstrap CI | SAU: Repeated Nested CV AUC [CI hiệu chỉnh] |
|---|---|---|---|---|
| cardio | full | 0.8014 | 0.8014 [0.7981, 0.8051] | 0.8016 [0.7976, 0.8056] |
| cardio | screening | 0.7905 | — | NOT COMPLETED |
| diabetes | full | 0.9787 | 0.9787 [0.9775, 0.9797] | 0.9787 [0.9774, 0.9800] |
| diabetes | screening | 0.8299 | — | 0.8302 [0.8251, 0.8353] |
| hypertension | full | 0.4990 | 0.4990 [0.4960, 0.5020] | 0.4990 [0.4944, 0.5035] |
| hypertension_nhanes | full | 0.7288 | 0.7288 [0.7131, 0.7439] | 0.7270 [0.7118, 0.7423] |
| hypertension_nhanes | screening | 0.7241 | — | NOT COMPLETED |

Giá trị 'TRƯỚC' không bị thay đổi. Chênh lệch giữa hai cột AUC chủ yếu do cách chia fold/seed; CI hiệu chỉnh rộng hơn CI bootstrap có điều kiện.

## Kết quả kiểm thử

- pytest: **222 passed**, 0 failed, 0 skipped, thời gian 63.7s
- Môi trường: Python 3.12.3; Linux-6.18.44-fc-v726-x86_64-with-glibc2.39
- compileall: OK
- Thời điểm: 2026-11-22T12:27:31Z

Baseline trước revision: 128 passed, 90 warnings, 28.76s (`baseline_test_results.txt`).

## Vấn đề chưa giải quyết

- Nguồn gốc/license/version của 3 dataset Kaggle và quy tắc raw→cleaned của Cardio (`data/raw/PROVENANCE_GAP_TABLE.md`).
- 37 hàng NHANES BPDiaAve=0 và 11 hàng trùng Diabetes sau `clean()` chưa sửa (tránh đổi kết quả lịch sử).
- Chưa có cohort ngoại kiểm / locked test; chưa dùng Group CV cho các vector đặc trưng trùng (Cardio ≈2.3% hàng test).
- Detector nhiễu nhãn có độ nhạy thấp với nhiễu mức thấp/vừa và nhiễu phụ thuộc lớp; detector mức mẫu có precision thấp.
- Các pickle trong `models/` cũ tạo bằng scikit-learn 1.8.0 (InconsistentVersionWarning khi nạp bằng 1.9.1).
- Văn bản cũ trong báo cáo/model cards chưa được viết lại từng câu; chỉ có khối AUTO-GENERATED mới và nhãn HISTORICAL.
