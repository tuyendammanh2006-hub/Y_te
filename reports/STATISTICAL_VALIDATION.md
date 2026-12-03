# STATISTICAL VALIDATION (tự sinh từ reports/results/)

## Phương pháp
- **Độ bất định của quy trình:** Repeated Nested Stratified CV; CI 95% là t-interval cho trung bình qua (repeat, fold) với phương sai hiệu chỉnh Nadeau–Bengio `(1/J + n_test/n_train)·s²`.
- **So sánh mô hình:** ghép cặp theo (repeat, fold); kiểm định t hiệu chỉnh Nadeau–Bengio trên ΔAUC; Holm trong từng dataset; cặp được định nghĩa trước (mỗi mô hình phức tạp vs LogisticRegression).
- **DeLong/McNemar:** chỉ phù hợp cho xác nhận trên locked test độc lập; dự án CHƯA có locked test nên các kết quả OOF cũ được giữ dưới nhãn EXPLORATORY.
- **Conformal:** Split Conformal, q_hat hữu hạn mẫu, đánh giá trên test độc lập.

## Kết quả hiện hành
| Dataset | Track | ROC-AUC [CI 95% hiệu chỉnh] | Avg Precision | Brier | Log Loss | F1 | Sens | Spec | ECE | Cal. slope | Repeats |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cardio | full | 0.8016 [0.7976, 0.8056] | 0.7829 | 0.1804 | 0.5408 | 0.7224 | 0.6972 | 0.7716 | 0.0094 | 0.9880 | 5/5 |
| cardio | screening | 0.7908 [0.7863, 0.7953] | 0.7735 | 0.1855 | 0.5528 | 0.7134 | 0.6890 | 0.7624 | 0.0097 | 0.9833 | 5/5 |
| diabetes | full | 0.9787 [0.9774, 0.9800] | 0.8867 | 0.0560 | 0.1647 | 0.6381 | 0.9131 | 0.9082 | 0.0861 | 0.9861 | 5/5 |
| diabetes | screening | 0.8302 [0.8251, 0.8353] | 0.3149 | 0.1753 | 0.5146 | 0.3366 | 0.7913 | 0.7183 | 0.2732 | 0.9447 | 5/5 |
| hypertension | full | 0.4990 [0.4944, 0.5035] | 0.7185 | 0.2394 | 0.6715 | 0.6708 | 0.6483 | 0.3502 | 0.1755 | -0.0549 | 3/3 |
| hypertension_nhanes | full | 0.7270 [0.7118, 0.7423] | 0.5491 | 0.2120 | 0.6121 | 0.5924 | 0.6844 | 0.6552 | 0.1209 | 0.9414 | 5/5 |

### So sánh ghép cặp
| Dataset | Track | A vs B | ΔAUC (A−B) | CI 95% hiệu chỉnh | Cohen dz | p (NB) | p (Holm) | Kết luận |
|---|---|---|---|---|---|---|---|---|
| cardio | full | RandomForest vs LogisticRegression | +0.0085 | [0.0075, 0.0096] | 8.94 | 1.158e-14 | 3.473e-14 | RandomForest có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| cardio | full | XGBoost vs LogisticRegression | +0.0067 | [0.0051, 0.0082] | 4.67 | 7.425e-09 | 7.425e-09 | XGBoost có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| cardio | full | LightGBM vs LogisticRegression | +0.0074 | [0.0058, 0.0090] | 5.17 | 1.067e-09 | 2.134e-09 | LightGBM có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| cardio | full | CatBoost vs LogisticRegression | +0.0099 | [0.0087, 0.0110] | 9.39 | 3.898e-15 | 1.559e-14 | CatBoost có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| cardio | full | nested_selected vs AgeOnly_LR | +0.1653 | [0.1599, 0.1707] | 33.87 | 3.744e-28 | 7.488e-28 |  |
| cardio | full | nested_selected vs AgeBMI_LR | +0.1330 | [0.1283, 0.1377] | 31.61 | 1.944e-27 | 1.944e-27 |  |
| cardio | full | nested_selected vs Majority | +0.3016 | [0.2976, 0.3056] | 82.84 | 1.889e-37 | 5.666e-37 |  |
| cardio | screening | RandomForest vs LogisticRegression | +0.0066 | [0.0051, 0.0081] | 4.97 | 2.333e-09 | 6.998e-09 | RandomForest có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| cardio | screening | XGBoost vs LogisticRegression | +0.0047 | [0.0030, 0.0064] | 3.15 | 4.906e-06 | 4.906e-06 | XGBoost có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| cardio | screening | LightGBM vs LogisticRegression | +0.0053 | [0.0036, 0.0070] | 3.51 | 9.586e-07 | 1.917e-06 | LightGBM có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| cardio | screening | CatBoost vs LogisticRegression | +0.0081 | [0.0070, 0.0092] | 8.37 | 4.956e-14 | 1.982e-13 | CatBoost có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| cardio | screening | nested_selected vs AgeOnly_LR | +0.1545 | [0.1494, 0.1596] | 33.50 | 4.867e-28 | 9.734e-28 |  |
| cardio | screening | nested_selected vs AgeBMI_LR | +0.1222 | [0.1178, 0.1266] | 30.67 | 3.99e-27 | 3.99e-27 |  |
| cardio | screening | nested_selected vs Majority | +0.2908 | [0.2863, 0.2953] | 71.18 | 7.152e-36 | 2.146e-35 |  |
| diabetes | full | RandomForest vs LogisticRegression | +0.0145 | [0.0136, 0.0155] | 16.62 | 7.867e-21 | 3.147e-20 | RandomForest có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| diabetes | full | XGBoost vs LogisticRegression | +0.0162 | [0.0149, 0.0174] | 14.71 | 1.363e-19 | 2.727e-19 | XGBoost có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| diabetes | full | LightGBM vs LogisticRegression | +0.0147 | [0.0133, 0.0162] | 11.23 | 6.968e-17 | 6.968e-17 | LightGBM có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| diabetes | full | CatBoost vs LogisticRegression | +0.0169 | [0.0157, 0.0181] | 15.72 | 2.936e-20 | 8.808e-20 | CatBoost có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| diabetes | full | nested_selected vs AgeOnly_LR | +0.2050 | [0.2003, 0.2096] | 49.17 | 5.057e-32 | 1.011e-31 |  |
| diabetes | full | nested_selected vs AgeBMI_LR | +0.1662 | [0.1619, 0.1706] | 42.66 | 1.512e-30 | 1.512e-30 |  |
| diabetes | full | nested_selected vs Majority | +0.4787 | [0.4774, 0.4800] | 406.84 | 4.923e-54 | 1.477e-53 |  |
| diabetes | screening | RandomForest vs LogisticRegression | -0.0102 | [-0.0127, -0.0077] | -4.61 | 9.333e-09 | 3.733e-08 | RandomForest có AUC THẤP hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| diabetes | screening | XGBoost vs LogisticRegression | -0.0032 | [-0.0049, -0.0015] | -2.10 | 0.0006834 | 0.001367 | XGBoost có AUC THẤP hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| diabetes | screening | LightGBM vs LogisticRegression | -0.0039 | [-0.0058, -0.0020] | -2.24 | 0.0003442 | 0.001033 | LightGBM có AUC THẤP hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| diabetes | screening | CatBoost vs LogisticRegression | +0.0014 | [0.0001, 0.0026] | 1.20 | 0.03482 | 0.03482 | CatBoost có AUC CAO hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| diabetes | screening | nested_selected vs AgeOnly_LR | +0.0565 | [0.0536, 0.0593] | 22.01 | 1.055e-23 | 2.11e-23 |  |
| diabetes | screening | nested_selected vs AgeBMI_LR | +0.0177 | [0.0161, 0.0194] | 11.92 | 1.766e-17 | 1.766e-17 |  |
| diabetes | screening | nested_selected vs Majority | +0.3302 | [0.3251, 0.3353] | 71.70 | 6.012e-36 | 1.804e-35 |  |
| hypertension | full | XGBoost vs LogisticRegression | +0.0042 | [0.0009, 0.0074] | 1.52 | 0.01718 | 0.05153 | KHÔNG đủ bằng chứng về khác biệt AUC sau hiệu chỉnh đa kiểm định |
| hypertension | full | LightGBM vs LogisticRegression | +0.0036 | [-0.0003, 0.0074] | 1.12 | 0.06725 | 0.09415 | KHÔNG đủ bằng chứng về khác biệt AUC sau hiệu chỉnh đa kiểm định |
| hypertension | full | CatBoost vs LogisticRegression | +0.0044 | [0.0001, 0.0087] | 1.23 | 0.04707 | 0.09415 | KHÔNG đủ bằng chứng về khác biệt AUC sau hiệu chỉnh đa kiểm định |
| hypertension | full | nested_selected vs AgeOnly_LR | -0.0032 | [-0.0100, 0.0037] | -0.56 | 0.3367 | 1 |  |
| hypertension | full | nested_selected vs AgeBMI_LR | -0.0020 | [-0.0082, 0.0042] | -0.40 | 0.4939 | 1 |  |
| hypertension | full | nested_selected vs Majority | -0.0010 | [-0.0056, 0.0035] | -0.28 | 0.6323 | 1 |  |
| hypertension_nhanes | full | RandomForest vs LogisticRegression | -0.0129 | [-0.0260, 0.0003] | -1.09 | 0.05459 | 0.05459 | KHÔNG đủ bằng chứng về khác biệt AUC sau hiệu chỉnh đa kiểm định |
| hypertension_nhanes | full | XGBoost vs LogisticRegression | -0.0301 | [-0.0446, -0.0156] | -2.30 | 0.0002601 | 0.0007802 | XGBoost có AUC THẤP hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| hypertension_nhanes | full | LightGBM vs LogisticRegression | -0.0376 | [-0.0525, -0.0227] | -2.81 | 2.4e-05 | 9.599e-05 | LightGBM có AUC THẤP hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| hypertension_nhanes | full | CatBoost vs LogisticRegression | -0.0166 | [-0.0294, -0.0039] | -1.45 | 0.01275 | 0.02549 | CatBoost có AUC THẤP hơn LogisticRegression có ý nghĩa sau Holm (α=0.05), chỉ trong phạm vi dữ liệu này |
| hypertension_nhanes | full | nested_selected vs AgeOnly_LR | +0.0382 | [0.0238, 0.0525] | 2.96 | 1.19e-05 | 2.38e-05 |  |
| hypertension_nhanes | full | nested_selected vs AgeBMI_LR | +0.0267 | [0.0123, 0.0411] | 2.07 | 0.0007911 | 0.0007911 |  |
| hypertension_nhanes | full | nested_selected vs Majority | +0.2270 | [0.2118, 0.2423] | 16.52 | 9.107e-21 | 2.732e-20 |  |

## Conformal
| Tag | Thuật toán | Target | q_hat | Calibration cov. | Independent-test cov. [CP 95%] | n_test | Mean set size | Singleton | Uncertain {0,1} | Empty {} | Cov. lớp dương | Cov. lớp âm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cardio_screening | CatBoost | 0.90 | 0.7094 | 0.9001 | 0.9031 [0.8980, 0.9080] | 13,740 | 1.455 | 0.545 | 0.455 | 0.000 | 0.896 | 0.910 |
| cardio | CatBoost | 0.90 | 0.7251 | 0.9001 | 0.9064 [0.9014, 0.9112] | 13,740 | 1.442 | 0.558 | 0.442 | 0.000 | 0.907 | 0.906 |
| diabetes_screening | LogisticRegression | 0.90 | 0.7156 | 0.9001 | 0.8992 [0.8949, 0.9034] | 19,226 | 1.402 | 0.598 | 0.402 | 0.000 | 0.927 | 0.896 |
| diabetes | CatBoost | 0.90 | 0.4458 | 0.9001 | 0.8933 [0.8888, 0.8976] | 19,226 | 0.966 | 0.966 | 0.000 | 0.034 | 0.875 | 0.895 |
| hypertension_nhanes | LogisticRegression | 0.90 | 0.6937 | 0.9019 | 0.8888 [0.8655, 0.9093] | 836 | 1.547 | 0.453 | 0.547 | 0.000 | 0.926 | 0.868 |
| hypertension | LightGBM | 0.90 | 0.5472 | 0.9000 | 0.8997 [0.8965, 0.9028] | 34,997 | 1.742 | 0.258 | 0.742 | 0.000 | 0.935 | 0.810 |

## Kết quả EXPLORATORY (OOF cũ — không dùng làm bằng chứng xác nhận)

| Dataset | Test | Cặp | p (không hiệu chỉnh) | Lý do gắn nhãn |
|---|---|---|---|---|
| cardio | delong | CatBoost vs RandomForest | 0.00095 | Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện |
| cardio | mcnemar | CatBoost vs RandomForest | 0.276 | Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện |
| diabetes | delong | CatBoost vs XGBoost | 1.16e-09 | Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện |
| diabetes | mcnemar | CatBoost vs XGBoost | 0 | Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện |
| hypertension | delong | LightGBM vs CatBoost | 0.818 | Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện |
| hypertension | mcnemar | LightGBM vs CatBoost | 5.14e-14 | Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện |
| hypertension_nhanes | delong | LogisticRegression vs RandomForest | 0.00247 | Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện |
| hypertension_nhanes | mcnemar | LogisticRegression vs RandomForest | 0.941 | Chọn cặp mô hình từ chính OOF + dự đoán OOF chồng lấn huấn luyện |

## Diễn giải bị bác bỏ ở revision V2
- ~~Bootstrap CI trên OOF là độ bất định của toàn bộ quy trình huấn luyện~~ — CI có điều kiện trên một bộ dự đoán OOF
- ~~p-value DeLong/McNemar trên OOF xác nhận mô hình A tốt hơn B~~ — Selection bias + giả định độc lập bị vi phạm

## Giới hạn
- CI hiệu chỉnh Nadeau–Bengio là xấp xỉ; độ bao phủ thực tế chưa được kiểm chứng bằng mô phỏng.
- Các lần lặp dùng chung một bộ dữ liệu hữu hạn; không bao phủ biến thiên quần thể/thiết bị/bệnh viện.
- Không có locked test hay ngoại kiểm độc lập.
- Kết quả không phải kiểm chứng lâm sàng.
