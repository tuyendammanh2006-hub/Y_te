# PHASE 0 – BASELINE AUDIT (trước khi chỉnh sửa)

- Thời điểm audit: 2026-11-19
- Thư mục dự án thực tế: `Y_te_v2_final_9_5_ready/Y_te_v2/` (ZIP giải nén; `.pytest_cache` nằm ngoài thư mục dự án)
- Môi trường audit: Python 3.12.3, 1 CPU, ~3 GB RAM, scikit-learn 1.9.1 (requirements.txt ghim 1.8.0), pandas 3.0.6, numpy 2.5.4, scipy 1.18.1, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10, shap 0.54.1, streamlit 1.67.0, plotly 7.1.0. PyTorch không được cài; **đính chính sau khi đọc `src/embedding.py`:** AutoEncoder trong ZIP này được cài bằng `sklearn.neural_network.MLPRegressor` (32-8-32), không dùng PyTorch, nên việc thiếu PyTorch không ảnh hưởng đến việc kiểm chứng.
- Baseline test: `128 passed, 90 warnings in 28.76s` (xem `baseline_test_results.txt`). 90 warnings chủ yếu là `InconsistentVersionWarning` do pickle tạo bằng sklearn 1.8.0 nhưng nạp bằng 1.9.1 (đã được manifest cũ ghi nhận).
- Inventory artifact + SHA256: `baseline_artifact_inventory.json` (tạo bằng `src/revision_tools/make_inventory.py`).

Mọi nhận định dưới đây được tách thành **[ĐÃ XÁC MINH]** (đã đọc code/chạy trực tiếp) và **[SUY LUẬN]** (chưa chạy kiểm chứng).

## 1. Pipeline thực tế

1. `data/raw/*.csv` → `data_pipeline.load_raw()` → `clean()` (bỏ id, `drop_duplicates()`, lọc sinh lý, dựng nhãn `_label`, các cột `shared_*`).
2. Không impute ở `clean()`; imputer/scaler/one-hot nằm trong `ColumnTransformer` (`build_preprocessor()`), được tạo mới và fit lại trong mỗi fold. **[ĐÃ XÁC MINH]** qua `cv_utils.py`.
3. `train_models.train_disease()` gọi `cv_utils.run_nested_model_selection()`:
   - Outer 5-fold stratified (seed 42) → inner 3-fold (seed 42 + outer_idx) chọn thuật toán theo ROC-AUC trung bình → refit trên outer-train → dự đoán outer-test ⇒ cột `nested_selected_prob`.
   - Thêm một vòng `run_multimodel_oof()` 5-fold trên toàn bộ dữ liệu (cùng seed 42 ⇒ **cùng cách chia fold với outer**) cho 5 thuật toán ⇒ các cột `oof_prob_<Model>`; thuật toán thắng được refit trên 100% dữ liệu làm `best_model.pkl`.
4. `{disease}_oof_predictions.csv` là nguồn cho `advanced_evaluation.py` (calibration, McNemar, DeLong, bootstrap, conformal, fairness, DCA…).
5. Dashboard (`app/main.py`, 1459 dòng) đọc `models/*.pkl`, `reports/advanced_evaluation.json`, `data/processed/*_demo_sample_*.csv`. **Các `demo_sample` là mẫu con của chính dữ liệu đã dùng để refit mô hình cuối ⇒ in-sample.** Chỉ dùng cho demo/SHAP nền.
6. Không có tập test độc lập (locked test) nào. Tên file `*_X_test_raw.csv`/`*_y_test.csv` là di sản của phiên bản chia 80/20 cũ; không còn được dùng làm nguồn đánh giá chính thức (**[SUY LUẬN]** – cần kiểm tra thêm ở Phase 6).

## 2. Kết quả chính thức hiện tại (Nested Outer OOF, từ `models/*_best_model_metadata.json`)

| Dataset | N | Tỷ lệ dương | Thuật toán được chọn nhiều nhất | Pooled nested AUC | Outer AUC mean ± SD (5 fold) |
|---|---|---|---|---|---|
| Cardio | 68,699 | 0.495 | CatBoost (5/5) | 0.8014 | 0.8015 ± 0.0055 |
| Diabetes (Track B) | 96,128 | 0.088 | CatBoost (5/5) | 0.9787 | 0.9787 ± 0.0012 |
| Hypertension Kaggle | 174,982 | 0.719 | CatBoost (4/5), RF (1/5) | 0.4990 | 0.4988 ± 0.0033 |
| Hypertension NHANES | 4,177 | 0.355 | LogisticRegression (5/5) | 0.7288 | 0.7293 ± 0.0170 |

Đây là **baseline**; các số này không bị thay đổi trong đợt revision, chỉ được bổ sung thêm cách đánh giá độ bất định.

## 3. Phần nào hoạt động tốt (giữ nguyên)

- Preprocessing fit lại trong từng fold (không leakage thống kê tiền xử lý). **[ĐÃ XÁC MINH]**
- Nested CV có inner selection chỉ trên outer-train; số liệu "official" tách khỏi full-data CV dùng để chọn mô hình triển khai; có `NestedCVArtifactError` để fail-loud. **[ĐÃ XÁC MINH]**
- Phân tách Track A/B và `endpoint_type`/`screening_status` trong `config.py`; biến định nghĩa nhãn NHANES (BPSysAve/BPDiaAve) bị loại khỏi đầu vào. **[ĐÃ XÁC MINH]**
- Label Validity Check (Cohen's d, AUC đơn biến, Mann-Whitney, Bonferroni) phát hiện đúng hiện tượng Hypertension Kaggle: SBP trung bình 134.46 (High) vs 134.61 (Low), d = −0.0058, AUC = 0.5017; DBP 89.47 vs 89.39, d = 0.0046, AUC = 0.5013. **[ĐÃ XÁC MINH]** từ `reports/data_quality_report.json`.
- Có manifest SHA256 cho 5 file raw (`reports/reproducibility_manifest.json`) và test kiểm tra nó.
- Các docstring của `conformal_*` và `_best_second_names` đã thừa nhận giới hạn phương pháp (nhưng code và Dashboard chưa sửa tương ứng).

## 4. Nguy cơ statistical bias / diễn giải vượt bằng chứng

| # | Vị trí | Vấn đề | Mức độ |
|---|---|---|---|
| B1 | `bootstrap_auc_ci()` | Resample hàng của OOF predictions ⇒ CI **có điều kiện** trên các dự đoán đã sinh; không chứa phương sai do chia fold, chọn mô hình, khởi tạo mô hình. CI rất hẹp (Cardio 0.7981–0.8051; Diabetes 0.9775–0.9797) và Dashboard mô tả là "khoảng tin cậy 95%" không kèm giới hạn. | Cao |
| B2 | `conformal_prediction_analysis()` | q_hat tính từ chính các score OOF, rồi đo coverage trên **cùng** các score ⇒ coverage ≈ 90% gần như tautology (hệ quả của cách định nghĩa quantile), không phải kiểm chứng độc lập. Kết quả hiện tại: coverage = 0.9000 (Cardio, Diabetes, Hypertension) và 0.9006 (NHANES). | Cao |
| B3 | Dashboard (`app/main.py` ~l.586) | q_hat được tính từ xác suất **nested OOF** (mô hình khác nhau mỗi fold) nhưng áp cho xác suất của mô hình **refit trên 100% dữ liệu** ⇒ không cùng phân phối score; "độ phủ ≈ 90%" không có cơ sở cho bệnh nhân mới. Ngoài ra, nhánh `empty` được trả về nhưng ở `conformal_predict_single` có comment "không nên xảy ra" trong khi Diabetes có 1.7% empty. | Cao |
| B4 | `_best_second_names()` + `delong_test()` + `mcnemar_test()` | Chọn 2 mô hình tốt nhất bằng cùng OOF dùng để kiểm định ⇒ selection bias (winner's curse); DeLong coi các quan sát như độc lập trong khi dự đoán OOF đến từ các mô hình có tập train chồng lấn ⇒ phương sai bị đánh giá thấp, p-value quá nhỏ. Ví dụ: Diabetes DeLong p ≈ 0 với chênh AUC 0.0008; Hypertension Kaggle McNemar p ≈ 0 dù AUC ≈ 0.5. | Cao |
| B5 | `N_MCNEMAR_TESTS = 4`, `N_DELONG_TESTS = 4` | Hardcode số phép thử cho Bonferroni; không có family định nghĩa trước; không có effect size/CI cho chênh AUC. | Trung bình |
| B6 | `check_leakage_risk` | Ngưỡng AUC đơn biến chỉ bắt leakage tuyến tính/đơn biến; không bắt leakage tương tác, duplicate qua fold. | Trung bình |
| B7 | `HEALTH_SCORE_WEIGHTS` | Trọng số chủ quan, chưa có sensitivity/ablation. Cardio đạt 100/100 dù chưa có kiểm tra duplicate-near-identical qua fold hay kiểm tra lineage của file "cleaned". | Trung bình |
| B8 | Diabetes Track B (AUC 0.9787) | `HbA1c_level`, `blood_glucose_level` là biến gần định nghĩa nhãn; đã có cảnh báo trong config, nhưng cần đảm bảo mọi báo cáo/Dashboard không dùng AUC này để nói về "dự đoán sớm". | Trung bình |
| B9 | `composite_risk.py`, `recourse.py`, `embedding.py`, `explain.py` | **[SUY LUẬN – chưa đọc chi tiết ở Phase 0]** Cần kiểm tra ở Phase 8 xem ngôn ngữ có vượt bằng chứng (độc lập giữa bệnh, tính nhân quả của recourse/SHAP, ý nghĩa sinh học của embedding). | Cần kiểm tra |

## 5. Nguy cơ data leakage

- **Preprocessing:** không phát hiện leakage thống kê trong `cv_utils.py` (fit trong fold). **[ĐÃ XÁC MINH]**
- **Chọn mô hình/final candidate:** vòng full-data CV chọn `final_candidate_name` dùng cùng fold với outer ⇒ chỉ ảnh hưởng mô hình triển khai, không ảnh hưởng số "official". **[ĐÃ XÁC MINH]**
- **Duplicate/near-duplicate qua fold:** `clean()` chỉ `drop_duplicates()` sau khi bỏ cột id. Dataset Cardio vốn có nhiều tổ hợp đặc trưng trùng nhau với id khác ⇒ đã bị loại khi trùng hoàn toàn; nhưng near-duplicate (sai khác làm tròn tuổi/chiều cao) chưa được kiểm tra. **[SUY LUẬN – sẽ kiểm tra ở Phase 6/10]**
- **Dashboard in-sample:** `demo_sample_*` nằm trong tập refit cuối; mọi số liệu tính trên đó là in-sample và không được dùng làm hiệu năng.
- **Fairness mitigation theo nhóm (`fairness_mitigation_group_threshold`):** **[SUY LUẬN]** cần xác nhận ngưỡng theo nhóm được chọn trên dữ liệu khác với dữ liệu báo cáo. Sẽ kiểm tra ở Phase 7.
- **Lineage file `cardio_train_cleaned.csv`:** raw = 70,000 dòng; cleaned = 68,723 dòng; pipeline sau cùng còn 68,699. Quy tắc tạo file cleaned **không được ghi** trong repo (khoảng ap_hi: 70–240, ap_lo: 40–182, height 120–207, weight 30–200 khác khoảng trong `clean()`). Đây là **GAP provenance** (Phase 4).

## 6. Thiếu khả năng tái lập

- Pickle tạo ở sklearn 1.8.0, môi trường hiện tại 1.9.1 (InconsistentVersionWarning). `requirements.txt` ghim phiên bản không còn khớp môi trường kiểm chứng.
- Không lưu timestamp/seed/phiên bản thư viện theo từng thí nghiệm; `reproducibility_manifest.json` chỉ hash file raw và ghi chú.
- Không có chế độ quick/research, không có checkpoint/resume.
- Kết quả được ghi tay ở nhiều nơi: `README.md`, `reports/final_report.md`, `project_evaluation.md`, `DEFENSE_READINESS.md`, `VERIFICATION_STATUS.md`, model cards, slides, submission PDF/PPTX ⇒ nguy cơ không đồng bộ (sẽ kiểm tra bằng script ở Phase 9; chưa đối chiếu từng số ở Phase 0).
- (Đính chính) `embedding.py` dùng sklearn MLPRegressor chứ không phải PyTorch; nhận định ban đầu về PyTorch thiếu trong requirements là SAI và đã được loại bỏ.

## 7. Kết luận đang vượt bằng chứng (cần sửa ở Phase 11)

- Mô tả bootstrap CI là độ bất định của hiệu năng mô hình (B1).
- Mô tả "conformal prediction ... mức tin cậy mục tiêu 90% ... độ phủ được kiểm chứng" (B2, B3).
- Kết luận "mô hình #1 khác mô hình #2 có ý nghĩa thống kê" từ DeLong/McNemar OOF (B4).
- Diễn giải Dataset Health Score như một thang đo (B7) – docstring đã cảnh báo nhưng Dashboard/báo cáo chưa chắc nhất quán.
- Các báo cáo hiện dùng ngôn ngữ như "9.5 ready" (tên thư mục ZIP) – chỉ là tên đặt, không phải đánh giá khoa học; sẽ không dùng lại trong báo cáo revision.

## 8. Cần giữ nguyên

- Kiến trúc config-driven, `train_models.py`/`cv_utils.py` (chỉ bổ sung, không viết lại).
- Kết quả nested hiện tại (giữ lại làm *Historical/Current Official Results*, thêm nhãn rõ ràng).
- Dữ liệu raw, manifest SHA256, các test hiện có (128 test, không xóa/không nới lỏng).
- Phát hiện Hypertension Kaggle label-validity (giữ như "phát hiện cần tái kiểm chứng", **không** kết luận nhãn là ngẫu nhiên hoàn toàn).
- Dashboard hiện đại; chỉ chỉnh nội dung/nhãn cho đúng trạng thái nghiên cứu.

## 9. Ràng buộc tài nguyên ảnh hưởng đến phạm vi

Phát hiện thêm trong quá trình làm (ngoài Phase 0): README ghi Hypertension Kaggle ROC-AUC ≈ 0.4993 với LightGBM là mô hình tốt nhất, trong khi metadata nested cho 0.4990 với CatBoost (4/5 fold); `VERIFICATION_STATUS.md` ghi 125 test passed trong khi baseline chạy lại cho 128 passed ⇒ chưa đồng bộ giữa các tài liệu.

Máy kiểm chứng chỉ có 1 CPU, ~3 GB RAM. Nested CV 5 mô hình trên Hypertension Kaggle (175k dòng) hoặc Repeated Nested CV đầy đủ trên các dataset lớn có thể tốn nhiều giờ; ước lượng thực tế sẽ đo ở bước đầu Phase 1. Mọi cấu hình chưa được chạy sẽ ghi **NOT COMPLETED**, không báo PASS.
