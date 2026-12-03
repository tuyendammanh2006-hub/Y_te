# RESEARCH READINESS (revision V2)

Tự đánh giá, sinh từ `reports/results/` (2026-11-22T12:27:32Z). Không phải đánh giá của chuyên gia bên ngoài.

| Tiêu chí | Đánh giá | Căn cứ |
|---|---|---|
| Methodological validity | Khá, còn hạn chế | Preprocessing fit trong fold; selection trong inner CV; Repeated Nested CV hoàn thành 5 cấu hình official; chưa có locked test/Group CV |
| Statistical validity | Khá | CI Nadeau–Bengio, so sánh ghép cặp định nghĩa trước + Holm, Split Conformal có test độc lập; DeLong/McNemar cũ chỉ EXPLORATORY; chưa kiểm chứng độ bao phủ CI bằng mô phỏng |
| Data provenance | Yếu | 3/4 dataset UNVERIFIED SOURCE METADATA; lineage Cardio raw→cleaned không có tài liệu |
| Reproducibility | Khá | Seed/config/env lưu theo thí nghiệm; checkpoint/resume; SSOT + validation; chưa kiểm tra trên máy khác; test: 222 passed / 0 failed / 0 skipped |
| Scientific contribution | Có tiềm năng, chưa đủ mạnh | Điểm mạnh: nhãn/ground truth rõ trong thí nghiệm nhiễu, ablation Health Score, quy trình thống kê. Hạn chế: detector nhạy thấp với nhiễu thấp/vừa và nhiễu phụ thuộc lớp; Health Score heuristic; 3 dataset |
| External validity | Yếu | Không có cohort độc lập cùng endpoint; NHANES endpoint dẫn xuất, dữ liệu resample không trọng số |
| Publication readiness | Chưa sẵn sàng nộp | Cần xác minh nguồn dữ liệu, cohort ngoại kiểm, mở rộng thí nghiệm nhiễu (độ nhạy, detector mạnh hơn), kiểm chứng CI bằng mô phỏng, đánh giá độc lập của người ngoài |

## Điều kiện nghiệm thu theo prompt

| Hạng mục | Trạng thái |
|---|---|
| Kiểm tra baseline | Hoàn thành |
| Sửa diễn giải Bootstrap CI | Hoàn thành |
| Đánh giá biến thiên quy trình huấn luyện | Hoàn thành một phần (cấu hình RESEARCH; 5 cấu hình official) |
| Tách calibration/test trong Conformal | Hoàn thành |
| Sửa phương pháp kiểm định so sánh mô hình | Hoàn thành ở mức thiết kế + thí nghiệm mới; xác nhận trên locked test: NOT COMPLETED |
| Model-selection bias | Đã xử lý trong thiết kế mới; kết quả cũ gắn EXPLORATORY |
| Dataset Provenance ở mức có bằng chứng | Một phần (GAP còn mở) |
| Controlled Label Noise | Hoàn thành |
| Sensitivity Analysis Health Score | Hoàn thành (phạm vi hạn chế) |
| Kiểm tra Data Leakage | Hoàn thành ở mức kiểm tra/test; Group CV chưa làm |
| Single Source of Truth | Hoàn thành; văn bản cũ chưa viết lại từng câu |
| Đồng bộ Model Cards và báo cáo | Một phần (khối AUTO-GENERATED) |
| Cập nhật Dashboard | Hoàn thành (kiểm bằng AppTest, không bằng trình duyệt) |
| Unit tests mới | Hoàn thành |
| Full test suite | 222 passed / 0 failed / 0 skipped |
| ZIP hoàn chỉnh | xem trạng thái cuối trong phản hồi |
