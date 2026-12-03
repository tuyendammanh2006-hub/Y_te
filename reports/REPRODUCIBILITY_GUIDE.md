# REPRODUCIBILITY GUIDE (revision V2)

## Môi trường đã dùng để kiểm chứng
Python 3.12.3, scikit-learn 1.9.1, pandas 3.0.6, numpy 2.5.4, scipy 1.18.1, xgboost 3.4.1, lightgbm 4.7.0, catboost 1.2.10, shap 0.54.1, streamlit 1.67.0, plotly 7.1.0, statsmodels 0.15.0, pytest 9.2.0 (1 CPU, ~3 GB RAM). Phiên bản chính xác của từng lần chạy thực nghiệm được ghi trong `configuration.json` của thư mục thí nghiệm (khóa `environment`).
Lưu ý: các file `models/*.pkl` cũ được tạo bằng scikit-learn 1.8.0 và gây `InconsistentVersionWarning` khi nạp bằng 1.9.1; kết quả revision V2 không phụ thuộc vào các pickle này (các thí nghiệm mới tự huấn luyện lại), trừ Dashboard.

## Cài đặt
```
pip install -r requirements.txt
pip install pytest   # nếu chưa có
```

## Chạy từng thí nghiệm (mỗi lệnh độc lập, có checkpoint/resume)
| Thí nghiệm | Lệnh | Đầu ra |
|---|---|---|
| Repeated Nested CV (QUICK, kiểm thử) | `python src/repeated_nested_cv.py --disease cardio --mode quick` | `reports/experiments/repeated_nested_cv/quick/` |
| Repeated Nested CV (RESEARCH) | `python src/repeated_nested_cv.py --disease cardio --mode research [--track screening]` | `.../research/<tag>/` (`configuration.json`, `repeat_*.json`, `summary.json`, CSV) |
| Split Conformal | `python src/split_conformal.py [--disease D --track T]` | `reports/experiments/split_conformal/`, `models/conformal/` |
| Label validity mở rộng | `python src/label_validity_extended.py` | `reports/experiments/label_validity/` |
| Controlled Label Noise | `python src/label_noise_experiment.py [--datasets ...] [--seeds N]` | `reports/experiments/label_noise_experiment/` |
| Health Score sensitivity | `python src/health_score_analysis.py` | `reports/experiments/health_score_sensitivity/` |
| Fairness / Robustness / Calibration / Embedding / Leakage | `python src/fairness_extended.py` · `robustness_extended.py` · `calibration_extended.py` · `embedding_evaluation.py` · `leakage_audit.py` | `reports/experiments/<tên>/` |
| Provenance registry | `python src/revision_tools/build_provenance.py` | `data/raw/provenance_registry.json` |
| Gom kết quả (SSOT) | `python src/reporting/results_loader.py` | `reports/results/*.json` |
| Kiểm tra nhất quán | `python src/reporting/validation.py` | `reports/results/validation_report.json` |
| Sinh báo cáo từ SSOT | `python src/reporting/report_generator.py` | `reports/results/results_tables.md`, `reports/STATISTICAL_VALIDATION.md`, khối AUTO-GENERATED |

Thí nghiệm bị gián đoạn: chạy lại đúng lệnh; các repeat/dataset đã có checkpoint sẽ được bỏ qua. Nếu `configuration.json` có `config_hash` khác cấu hình mới, chương trình từ chối ghi đè (xoá thư mục để chạy lại).

## Seed
Repeated CV: `42 + 1000·r` (outer), `+ outer_idx + 1` (inner). Split conformal: `20260101` (+17·k cho các lần chia lặp). Label noise: `crc32(base_seed|dataset|loại nhiễu|ρ|seed)`. Mọi seed nằm trong cấu hình/JSON kết quả.

## Test
```
python -m compileall -q src app run_app.py
pytest -q
```
Kết quả lần chạy cuối ghi ở `reports/revision_v2/final_test_results.json` (số passed/failed/skipped, thời gian, phiên bản).

## Dashboard
`python run_app.py` (hoặc `streamlit run app/main.py`). Dashboard chỉ **đọc** artifact; không chạy thí nghiệm nặng khi mở. Mục nào chưa có kết quả hiển thị "NOT COMPLETED".

## Giới hạn tái lập
- CatBoost/XGBoost/LightGBM trên CPU khác nhau có thể cho chênh lệch rất nhỏ ở mức làm tròn.
- Đường dẫn là tương đối theo `src/config.py`; chưa kiểm tra trên máy khác ngoài môi trường sandbox này.
