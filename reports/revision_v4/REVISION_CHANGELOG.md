# Revision V3 — Changelog

Date: 2026-11-29

## Thay đổi mã nguồn

1. `src/data_pipeline.py`
   - Thêm `policy="legacy_v2" | "strict_v3"`.
   - Giữ mặc định `legacy_v2` để tái lập artifacts cũ.
   - `strict_v3` giữ nguyên tuổi nguồn Diabetes dưới 1 thay vì clip thành 1 và loại trùng lần hai sau biến đổi.
   - `strict_v3` lọc SBP/DBP không dương ở NHANES-derived trước khi suy nhãn.
2. `src/repeated_nested_cv.py`
   - Thêm `cleaning_policy` cho API/CLI.
   - Lưu strict runs vào namespace `research_strict_v3`; không ghi đè `research` legacy.
3. `src/split_conformal.py`
   - Thêm `cleaning_policy` cho API/CLI.
   - Thêm hậu tố `_strict_v3` vào artifacts strict để không ghi đè legacy.
4. `tests/test_revision_v4_integrity.py`
   - Bổ sung regression tests cho số lượng hàng/duplicate/giá trị không dương và policy validation.
5. `src/revision_tools/research_integrity_audit.py`
   - Tạo báo cáo JSON/Markdown đối chiếu cleaning policy, raw hashes, Cardio raw→cleaned, NHANES BP validity, baseline và Group CV.

## Thay đổi báo cáo

- Viết lại `reports/final_report.md`.
- Cập nhật `reports/THREATS_TO_VALIDITY.md` với trạng thái đã xử lý/chưa xử lý.
- Tạo DOCX AIESI 2027 có 10 hình và bảng so sánh `legacy_v2`–`strict_v3`.
- Lưu bản cũ ở `reports/archive/` để truy nguyên.

## Kiểm chứng

- 42 regression tests tập trung: passed.
- `compileall` trên `src` và `tests`: passed.
- Full pytest trong môi trường hiện tại bị dừng tại test Cleanlab do thiếu package `cleanlab`; log 226 passed trước đó thuộc môi trường Python 3.12.7 ngày 28/11/2026, không phải lần chạy lại hiện tại.
- Không retrain mô hình trong revision này. Mọi model metrics/conformal/fairness/robustness trong bài vẫn là `legacy_v2`.

6. `README.md` và dependency research
   - Viết lại README để phân biệt rõ `legacy_v2` và `strict_v3`, giới hạn dữ liệu và cách chạy.
   - Thêm `requirements-research.txt` cho dependency Cleanlab tùy chọn, giúp tái lập test/tiện ích phân tích nhiễu nhãn.
7. Hoàn thiện bản thảo
   - Đánh số liên tục sáu bảng, kiểm tra 10 hình và 15 trang bằng render PNG.
   - Bản thảo cuối: `submission/Y_te_v2_AIESI_2027_Bao_cao_viet_lai_V3.docx`.
