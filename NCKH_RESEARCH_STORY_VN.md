# Y_te — Bản tóm tắt nghiên cứu để bảo vệ (cấp trường)

> Tài liệu này là **lớp trình bày gọn** của dự án. Mọi con số lấy từ các file kết quả trong `reports/revision_v6_execution/` và `reports/revision_v7_deepdive/`. Phần nào chưa làm được được ghi rõ ở mục 5.

## 1. Câu hỏi nghiên cứu chính

> **Với các bộ dữ liệu y tế công khai, mô hình học máy có đáng tin để dự đoán nguy cơ bệnh không, và nó đóng góp thêm bao nhiêu so với mô hình đơn giản (tuổi + BMI)?**

Để trả lời, mỗi bộ dữ liệu đi qua **4 câu hỏi kiểm tra** (thang bằng chứng):

| # | Câu hỏi | Cách kiểm tra |
|---|---|---|
| 1 | Nhãn có hợp lệ không? | Đối chiếu nhãn với huyết áp đo trong chính bộ dữ liệu, AUC từng đặc trưng, kiểm định hoán vị nhãn |
| 2 | Đặc trưng có "làm lộ" nhãn không? | Ablation: bỏ/giữ các biến định nghĩa bệnh (HbA1c, đường huyết, huyết áp) |
| 3 | Học máy hơn baseline bao nhiêu? | Nested CV lặp 5 repeat × 5 outer × 3 inner, 5 mô hình, so với Majority / chỉ tuổi / tuổi + BMI, hiệu chỉnh Holm |
| 4 | Xác suất có đáng tin, có ích và công bằng không? | Hiệu chuẩn, decision-curve (net benefit), kiểm định theo chu kỳ NHANES, phân tích theo nhóm |

## 2. Kết quả theo từng bộ dữ liệu

| Dữ liệu | (1) Nhãn | (2) Rò rỉ đặc trưng | (3) AUC nested (CI 95%) và so với tuổi + BMI | (4) Xác suất |
|---|---|---|---|---|
| **Hypertension Kaggle** | **Không hợp lệ.** Tỉ lệ nhãn dương là 71,8% khi huyết áp ≥140/90 và 72,0% khi <140/90; AUC của từng đặc trưng ≤ 0,503 | — | 0,499 (0,495–0,503), n = 174.982 (5×5×3×5 hoàn tất); không vượt Majority (0,500) hay tuổi + BMI (0,501) | Không dùng |
| **NHANES CDC (2009–2012)** | Đã đối chiếu XPT gốc CDC (`DEMO/BMX/BPX` `fully_consistent = true`) và nối BPQ. Nhãn chính là huyết áp đo một lần (34,1% có trọng số); nhạy cảm BPQ: tự khai 30,3%, dùng thuốc 22,9%, đo/thuốc 44,5%, đo/tự khai 47,7% | Thêm huyết áp đo vào đặc trưng: AUC 0,970, so với 0,738 khi không có (vòng lặp định nghĩa) | Full (7 đặc trưng không BP): 0,738 (0,728–0,747); hơn tuổi + BMI **+0,017** | Quá cao (CITL −0,52, ECE 0,103), hiệu chuẩn lại còn ECE 0,040 |
| **Cardio** | Chưa xác minh nguồn | Huyết áp là nguồn tín hiệu chính: bỏ huyết áp thì AUC 0,70, chỉ giữ huyết áp thì 0,75 | Screening 0,791 (0,786–0,795); Full 0,802 (0,798–0,806); hơn tuổi + BMI **+0,12 đến +0,13** | Tốt (ECE 0,006) vì tỉ lệ dương ≈ 50% |
| **Diabetes** | Proxy chẩn đoán | HbA1c + đường huyết nâng AUC từ 0,83 lên 0,98 | Screening 0,830 (0,825–0,835), hơn tuổi + BMI chỉ **+0,018**; Full 0,979 | **Rất sai lệch:** ECE 0,273 và CITL −2,35 vì dùng class weight; hiệu chuẩn lại còn ECE 0,006 |

AUC trong cột (3) là trung bình fold trong nested CV với CI hiệu chỉnh Nadeau–Bengio; các phân tích ở cột (1), (2) là CV 5-fold một seed, dùng để chẩn đoán, không thay cho benchmark nested.

## 3. Bốn phát hiện để trình bày

1. **Một nhãn công khai có thể không chứa tín hiệu nào.** Bộ Hypertension Kaggle có cột huyết áp nhưng nhãn "tăng huyết áp" độc lập với chúng. Mọi mô hình cho AUC ≈ 0,50. Chỉ số AUC cao hay thấp đều vô nghĩa nếu chưa kiểm tra nhãn.
2. **AUC cao thường đến từ biến định nghĩa bệnh, không phải từ "dự đoán".** Diabetes: AUC 0,979 khi có HbA1c + đường huyết, 0,830 khi không có. NHANES: 0,970 khi đưa huyết áp đo vào, 0,738 khi không. Kết quả đáng dùng cho sàng lọc là các con số *không* có biến định nghĩa.
3. **Học máy chỉ hơn mô hình đơn giản một chút ở những bài toán sàng lọc thực sự.** Hơn tuổi + BMI +0,017 (NHANES) và +0,018 (Diabetes Screening). Giữa 5 thuật toán, chênh lệch thường dưới 0,01 AUC; với NHANES, LightGBM và XGBoost còn kém Logistic Regression (Holm p lần lượt 0,002 và 0,015 trên họ 24 kiểm định của đủ 6/6 tác vụ). Cardio hơn nhiều vì huyết áp có sẵn trong đặc trưng.
4. **Xác suất chưa hiệu chuẩn không phải rủi ro tuyệt đối.** Với Diabetes (tỉ lệ dương 8,8%), xác suất thô cao hơn thực tế rất nhiều. Decision-curve cho thấy mô hình thô có net benefit **âm** từ ngưỡng 0,14 trở lên (−0,015), còn bản đã hiệu chuẩn lại dương (+0,031). Với NHANES, mô hình đã hiệu chuẩn cho net benefit 0,247 ở ngưỡng 0,20, so với 0,214 nếu "xét nghiệm tất cả" và 0,239 với tuổi + BMI; lợi ích có thật nhưng nhỏ.

Kiểm định theo chu kỳ NHANES (phát triển trên một chu kỳ, kiểm trên chu kỳ còn lại, cả hai chiều): AUC ngoại kiểm 0,733–0,739, cao hơn tuổi + BMI 0,012–0,017. Theo nhóm, chênh lệch TPR giữa hai giới nhỏ (0,02–0,07) nhưng chênh lệch FPR là 0,12–0,21; theo chủng tộc chênh lệch TPR 0,13–0,27 và FPR 0,22–0,28; theo nhóm tuổi chênh lệch rất lớn (TPR 0,70–0,88). Đây là mô tả hành vi của ngưỡng, chưa áp dụng biện pháp giảm thiểu.

**Đối chiếu XPT gốc CDC và độ nhạy endpoint BPQ:** Cả 8 file XPT gốc (`DEMO`, `BMX`, `BPX`, `BPQ` cho chu kỳ 2009–2010 và 2011–2012; kèm SHA-256 trong `data/raw/XPT_MANIFEST.json`) đã được đối chiếu theo `SEQN` (`XPT_RECONCILIATION.json`): 0 cột lệch giá trị; 284 (2009–2010) và 418 (2011–2012) `SEQN` có trong CSV nhưng không có trong `BMX`/`BPX` đều không có giá trị khám nào (`csv_unmatched_with_nonmissing_values = 0`, `fully_consistent = true`), tức là người chỉ phỏng vấn. Phân tích độ nhạy endpoint có trọng số `WTMEC4YR` (Taylor linearization, `NHANES_BPQ_ENDPOINT_SENSITIVITY.csv`) cho thấy tỉ lệ huyết áp đo tăng ở một lần khám là 34,1% (CI 95%: 32,3%–35,9%, n = 11.335), tự khai từng được chẩn đoán (`BPQ020`) là 30,3% (28,5%–32,0%, n = 11.317), đang dùng thuốc hạ áp (`BPQ050A`) là 22,9% (21,0%–24,8%), tổ hợp đo tăng hoặc đang dùng thuốc là 44,5% (42,3%–46,7%), và đo tăng hoặc tự khai là 47,7% (45,6%–49,9%). Bảng chéo (`n = 11.317`): 2.256 người vừa đo cao vừa tự khai, 1.942 người đo cao nhưng chưa từng được chẩn đoán, 1.618 người tự khai nhưng huyết áp đo bình thường, và 5.501 người cả hai đều âm tính.

## 4. Phần lõi và phần phụ lục

- **Lõi để trình bày (4 phát hiện ở trên):** `reports/revision_v6_execution/` (benchmark, Holm, kiểm định chu kỳ), `reports/revision_v7_deepdive/` (hiệu chuẩn, decision-curve, ablation, tính hợp lệ nhãn).
- **Phụ lục, chỉ nhắc khi được hỏi:** AutoEncoder, UMAP, recourse, conformal, so sánh đồng mắc bệnh, dashboard, báo cáo PDF V5.

## 5. Hạn chế đã biết (nói thẳng trước khi bị hỏi)

- **Hypertension Kaggle đã hoàn tất benchmark nested 5×5×3×5** (AUC 0,499, CI 95%: 0,495–0,503; n = 174.982), khẳng định kết luận nhãn không có tín hiệu; riêng kiểm định hoán vị 20 lần trong V7 dùng CV 3-fold nên chỉ mang tính tham khảo bổ sung.
- **NHANES đã đối chiếu XPT gốc và bổ sung BPQ, nhưng nhãn mô hình chính vẫn là huyết áp đo một lần.** Cả 8 file XPT gốc của CDC đã được tải và đối chiếu từng cột (`data/raw/XPT_MANIFEST.json`, `XPT_RECONCILIATION.json` với `fully_consistent = true`), đồng thời đã tính độ nhạy endpoint với BPQ (`NHANES_BPQ_ENDPOINT_SENSITIVITY.csv`); tuy nhiên các benchmark huấn luyện ở mục 2 vẫn dùng nhãn huyết áp đo một lần (proxy).
- **Chưa có cohort độc lập thật sự.** Hai chu kỳ NHANES cùng chương trình khảo sát, nên đây là kiểm định theo thời gian.
- Nhãn NHANES là huyết áp đo một lần (proxy), nhãn Cardio chưa xác minh, nhãn Diabetes là proxy chẩn đoán. Kết quả phục vụ nghiên cứu, **không dùng để chẩn đoán hay quyết định điều trị**.
- Kiểm định Nadeau–Bengio trên 25 ước lượng fold tương quan là xấp xỉ; p rất nhỏ với chênh lệch dưới 0,01 AUC chỉ mang tính thăm dò.
- Các script phân tích V7 chạy trên máy 1 CPU với phiên bản thư viện khác V5 (xem `configuration.json`). Lưu ý trong `make_model()`, bốn thuật toán (LR, RF, LightGBM, CatBoost) dùng trọng số lớp cân bằng, còn XGBoost dùng cấu hình mặc định không đặt `scale_pos_weight` (các mô hình được chọn cho NHANES và Diabetes đều là LR/CatBoost nên kết luận về độ lệch xác suất thô vẫn giữ nguyên).

## 6. Câu hỏi phản biện thường gặp

1. **Vì sao AUC chỉ khoảng 0,74 mà vẫn đáng làm?** Vì mục tiêu là đo giá trị thực sự của học máy: so với tuổi + BMI nó chỉ hơn 0,017, và nhờ cách làm chặt chẽ ta biết kết quả đó đáng tin hơn một AUC 0,95 chưa kiểm tra.
2. **Khác gì mô hình chỉ dùng tuổi và BMI?** Hơn +0,017 (NHANES), +0,018 (Diabetes Screening), có ý nghĩa thống kê nhưng nhỏ; cải thiện lớn ở Cardio đến từ huyết áp.
3. **Dữ liệu từ đâu, có đáng tin không?** NHANES do CDC công bố: 6 file XPT thành phần (`DEMO/BMX/BPX`) đã được đối chiếu từng cột theo `SEQN` với kết quả 0 cột lệch giá trị (`fully_consistent = true` trong `XPT_RECONCILIATION.json`), và 2 file `BPQ` được nối bổ sung (cả 8 file XPT lưu SHA-256 trong `data/raw/XPT_MANIFEST.json`); ba bộ Kaggle chưa xác minh nguồn. Vì vậy dự án kiểm tra nhãn trước khi tin kết quả.
4. **Vì sao loại Hypertension Kaggle?** Nhãn độc lập với huyết áp trong chính bộ dữ liệu, AUC từng đặc trưng ≤ 0,503, mô hình không vượt mức ngẫu nhiên.
5. **AUC 0,979 của Diabetes có đáng tin không?** Nó đúng về mặt tính toán nhưng đến từ HbA1c và đường huyết, vốn là chỉ số chẩn đoán; không phải sàng lọc. Kết quả sàng lọc là 0,830.
6. **Ai dùng được kết quả, rủi ro khi dùng sai?** Dùng để minh họa và nghiên cứu. Rủi ro: hiểu xác suất thô như rủi ro thật (Diabetes bị cao rất nhiều), hoặc dùng cho người ngoài quần thể huấn luyện.
7. **Có kiểm định ngoài không?** Có kiểm định theo chu kỳ NHANES, chưa có cohort độc lập khác nguồn.
8. **Công bằng giữa các nhóm thế nào?** Chênh lệch TPR/FPR theo tuổi rất lớn, theo chủng tộc đáng kể; ta báo cáo chứ chưa giảm thiểu.
9. **Vì sao không dùng học sâu?** Dữ liệu dạng bảng, kích thước vừa phải; Logistic Regression và cây tăng cường đã đủ, và chênh lệch giữa các mô hình nhỏ.
10. **Tất cả 6/6 tác vụ benchmark đã chạy đủ chưa?** Đã hoàn tất cả 6/6 tác vụ theo chuẩn nested CV lặp 5×5×3×5 (`FULL_BENCHMARK_V6_SUMMARY.csv`); riêng Hypertension Kaggle (n = 174.982) đạt AUC nested 0,499 (0,495–0,503), xác nhận nhãn không chứa tín hiệu.

## 7. Dàn ý 10 slide

1. Vấn đề và câu hỏi nghiên cứu
2. Bốn nguồn dữ liệu và loại nhãn của từng nguồn
3. Phương pháp: nested CV lặp, baseline, chống rò rỉ, Holm
4. Phát hiện 1: nhãn Hypertension Kaggle không chứa tín hiệu
5. Phát hiện 2: biến định nghĩa bệnh làm AUC phồng lên (Diabetes, NHANES, Cardio)
6. Phát hiện 3: học máy hơn baseline bao nhiêu (bảng ΔAUC)
7. Phát hiện 4: hiệu chuẩn và decision-curve
8. Kiểm định theo chu kỳ NHANES và công bằng theo nhóm
9. Demo ngắn và cách dùng an toàn
10. Hạn chế và hướng phát triển

## 8. Chạy lại

```
python scripts/run_full_benchmark_v6.py            # benchmark đầy đủ, tiếp tục từ chỗ dở
python scripts/build_v6_status.py                  # tổng hợp + Holm + báo cáo chu kỳ
python scripts/evaluate_cycle_external_v6.py       # kiểm định theo chu kỳ NHANES
python scripts/deep_analysis_v7.py                 # hiệu chuẩn, decision-curve, ablation, tính hợp lệ nhãn
python scripts/restore_nhanes_xpt_bpq.py --download   # đối chiếu XPT gốc CDC, nối BPQ và tính độ nhạy endpoint
```
