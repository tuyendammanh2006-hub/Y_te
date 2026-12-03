# Release Notes — Y_te_v2 finalization / verification pass

## Trạng thái phát hành

Bản phát hành này được chốt theo nguyên tắc: **không thay đổi số liệu mô hình để
làm đẹp kết quả**. Các kết quả chính phải truy nguyên được về artifact Nested
Outer OOF trong `models/*_best_model_metadata.json`.

### 1. Nested CV — đã có artifact thật

Các metadata mô hình chính đều chứa `nested_metrics`, `nested_selection_counts`
và `official_performance.source = nested_cv_outer_oof`. Timestamp của các
metadata chính là 15/09/2026; vì vậy phần Nested CV không phải chỉ là code tồn
tại trên giấy.

Kết quả chính được báo cáo từ Nested Stratified 5-Fold CV (outer=5, inner=3):
- Hypertension Kaggle: ROC-AUC 0,49899
- Cardio: ROC-AUC 0,80143
- Diabetes: ROC-AUC 0,97871
- Hypertension NHANES: ROC-AUC 0,72882

### 2. Test suite

Verification cuối ngày 22/09/2026 ghi nhận:
- `pytest -q`: **125 passed**
- thời gian chạy: khoảng **32 giây**
- `python -m compileall -q src app run_app.py`: PASS

Lưu ý: các con số 97/120 trong các đoạn lịch sử của báo cáo phản ánh các
mốc kiểm thử trước đó, không phải trạng thái cuối. `final_report.md` dùng
125 test cho trạng thái phát hành.

### 3. Báo cáo đã bổ sung hình minh họa

`reports/final_report.md` nay nhúng các hình quan trọng từ `images/` (label
validity, external validation, calibration, Nested CV, ablation, DCA, ...).
Điều này giúp bản PDF/Markdown tự đứng độc lập hơn thay vì phụ thuộc vào
Dashboard.

### 4. Notebook

Các ghi chú về 8/8 notebook được giữ ở đúng ngữ cảnh lịch sử của từng đợt
review. Không dùng câu chữ đó để suy diễn rằng mọi notebook được chạy lại
ở cùng một timestamp với model artifacts.

### 5. Các hạng mục còn lại trước khi nộp

1. Kiểm tra PDF render cuối cùng của `final_report.md`, bảo đảm ảnh không bị
   vỡ trang/cắt chú thích.
2. Nếu hồ sơ yêu cầu slide, bổ sung/đóng gói `De_xuat_y_tuong_NCKH.pptx`.
3. Nếu muốn hoàn thiện sản phẩm Track A, bổ sung Patient Report PDF cho Track A.
4. Chạy smoke test Streamlit trên máy trình diễn trước buổi bảo vệ.
