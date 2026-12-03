# Nguồn gốc và giới hạn của `nhanes_raw.csv`

## Kết luận provenance

`nhanes_raw.csv` **không phải tệp dữ liệu NHANES nguyên bản tải trực tiếp từ CDC/NCHS**. Đây là bản sao bảng `NHANES` 10.000 hàng được phân phối qua R package `NHANES`, chứa các biến đo lường lấy từ các chu kỳ khảo sát 2009–2010 và 2011–2012 nhưng đã được xử lý/resample để phục vụ giảng dạy.

Tài liệu package mô tả `NHANESraw` có 20.293 quan sát cùng bốn biến trọng số; `NHANES` có 10.000 hàng được resample từ `NHANESraw` nhằm điều chỉnh tình trạng oversampling. Cùng tài liệu cảnh báo dữ liệu package đã được điều chỉnh cho mục đích giáo dục và **không phù hợp để dùng làm research database**; nghiên cứu phải tải các tệp gốc từ NHANES và làm theo hướng dẫn phân tích chính thức.

Nguồn tài liệu: R Documentation, `NHANES: NHANES 2009-2012 with adjusted weighting`, https://search.r-project.org/CRAN/refmans/NHANES/html/NHANES.html (truy cập 29/11/2026).

## Kiểm toán ID tại bản local

- Local file: 10.000 × 76.
- ID duy nhất: 6.779.
- Nhóm ID lặp: 2.133.
- Số dòng dư so với một dòng/ID: 3.221.
- Trong nhóm Age ≥18: 7.481 dòng nhưng 4.835 ID duy nhất. Việc giữ dòng đầu cho mỗi ID loại 2.646 dòng (35,37%).

Không được diễn giải các số này thành số người tham gia độc lập hoặc số liệu survey-weighted. Không thể đảo ngược resampling/dedup để tái tạo xác suất chọn mẫu hay phương sai thiết kế khảo sát.

## Vai trò được phép trong nghiên cứu hiện tại

Tạm thời chỉ sử dụng như một **thí nghiệm khám phá trên bộ dữ liệu giảng dạy đã resample** để kiểm tra khả năng chạy pipeline với nhãn huyết áp do dự án tự dẫn xuất. Không gọi là:

- dữ liệu CDC raw;
- cohort ngoại kiểm độc lập;
- mẫu đại diện dân số Hoa Kỳ;
- bằng chứng xác nhận chẩn đoán tăng huyết áp.

## Cần làm nếu tiếp tục hướng NHANES

1. Tải các tệp CDC/NCHS gốc theo đúng chu kỳ cần nghiên cứu (ví dụ DEMO, BPX, BMX và các bảng xét nghiệm cần thiết).
2. Ghép bảng theo `SEQN`; lưu lại version, ngày tải, hash, codebook, eligibility/skip patterns và lý do loại mẫu.
3. Giữ biến trọng số phù hợp với module đo lường (ví dụ MEC exam weights), cùng `SDMVSTRA` và `SDMVPSU`; khi gộp chu kỳ phải áp dụng hướng dẫn chu kỳ cụ thể của NCHS.
4. Phân tích bằng công cụ survey-aware và báo cáo weighted estimates, design-based SE/CI; kiểm tra cỡ mẫu hiệu dụng và độ tin cậy thống kê của từng subgroup.
5. Xác định endpoint là `survey_measured_elevated_bp` chứ không phải chẩn đoán đã xác nhận. Huyết áp tại một buổi khảo sát không tự động thay thế quy trình xác nhận chẩn đoán.

## Trích dẫn

Pruim R, Horton NJ, Kaplan D. *NHANES: Data from the US National Health and Nutrition Examination Study*. R package documentation. CRAN. https://cran.r-project.org/package=NHANES.

Centers for Disease Control and Prevention, National Center for Health Statistics. *Guidelines for High Quality Analyses of NHANES Data*. First published 26 January 2026. https://wwwn.cdc.gov/nchs/nhanes/QualityAnalysesGuidelines.aspx.
