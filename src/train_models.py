"""
train_models.py
================
Module "Risk Prediction" của đề cương (Mục 6.2): huấn luyện và so sánh
Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost cho MỖI bệnh.

CẬP NHẬT PHƯƠNG PHÁP ĐÁNH GIÁ (thay thế chia train/test 80/20 một lần bằng
STRATIFIED 5-FOLD CROSS-VALIDATION, Out-Of-Fold):
  - Trước đây: 1 lần train_test_split(test_size=0.2) duy nhất -> 1 con số AUC,
    có thể may/rủi tùy đúng những dòng nào rơi vào 20% test.
  - Bây giờ: chia dữ liệu thành 5 phần bằng nhau (giữ nguyên tỉ lệ nhãn), lần
    lượt dùng 4/5 để huấn luyện và 1/5 để dự đoán (out-of-fold), lặp lại 5
    lần sao cho MỌI bệnh nhân đều được dự đoán đúng 1 lần bởi 1 mô hình CHƯA
    từng nhìn thấy họ. Điều này cho AUC/Precision/Recall/... đáng tin cậy
    hơn (dùng được 100% cỡ mẫu để đánh giá) và cho biết cả mean ± std giữa
    các fold (đo độ ổn định), thay vì chỉ 1 điểm số duy nhất.
  - Preprocessor được fit LẠI TỪ ĐẦU bên trong MỖI fold (xem cv_utils.py) để
    tránh rò rỉ thống kê từ fold test vào bước tiền xử lý.
  - Mô hình triển khai cuối cùng (best_model.pkl) được huấn luyện lại trên
    100% dữ liệu SAU KHI đã chọn xong thuật toán tốt nhất bằng CV — CV dùng
    để ước lượng hiệu năng tổng quát hoá trung thực, mô hình cuối tận dụng
    toàn bộ dữ liệu có sẵn để tối đa chất lượng khi triển khai thực tế.

Lưu ra:
  - models/{disease}_preprocessor.pkl       (fit trên 100% dữ liệu)
  - models/{disease}_best_model.pkl         (fit trên 100% dữ liệu)
  - models/{disease}_metrics_comparison.csv
        LEGACY/NON-OFFICIAL: pooled OOF metrics (full-data CV, không nested)
        + CV mean±std cho mọi thuật toán — dùng để CHỌN thuật toán triển khai
        và cho McNemar/DeLong (so sánh thuật toán A vs B), KHÔNG dùng làm
        hiệu năng chính thức của hệ thống. Số liệu chính thức nằm ở
        best_model_metadata.json["official_performance"] (Nested Outer OOF).
  - models/{disease}_best_model_metadata.json
        ["official_performance"]: hiệu năng CHÍNH THỨC (Nested Outer OOF,
            is_official_performance=True) — dùng cho benchmark/model card/
            dashboard/report.
        ["deployment_model_selection"]: full-data CV dùng để chọn thuật toán
            triển khai — is_official_performance=False, KHÔNG phải ước lượng
            unbiased.
        ["metrics"]: LEGACY/NON-OFFICIAL, giữ để tương thích ngược.
  - data/processed/{disease}_oof_predictions.csv
        Toàn bộ dữ liệu (đặc trưng thô + cột shared_*/gender) + y_true +
        fold_id + oof_prob_<TênMôHình> cho CẢ 5 thuật toán — nguồn dữ liệu
        DUY NHẤT cho mọi phân tích chuyên sâu ở advanced_evaluation.py
        (calibration, error analysis, McNemar, DeLong, PR Curve, fairness,
        v.v.), tất cả đều dùng xác suất out-of-fold, không dùng lại dữ liệu
        mà mô hình cuối đã nhìn thấy lúc huấn luyện.
  - reports/{disease}_cv_fold_details.json  (chi tiết từng fold, mọi thuật toán)
  - data/processed/{disease}_demo_sample_X.csv, {disease}_demo_sample_y.csv
        LƯU Ý: đây KHÔNG còn là một tập test giữ lại theo nghĩa cũ (mô hình
        cuối đã huấn luyện trên 100% dữ liệu, bao gồm cả các dòng này) — chỉ
        còn là 1 mẫu đại diện (stratified sample) dùng cho mục đích demo/nền
        SHAP trên Dashboard. Mọi con số ĐÁNH GIÁ hiệu năng đều lấy từ
        {disease}_oof_predictions.csv ở trên, KHÔNG lấy từ 2 file này.

Chạy: python train_models.py
"""
import os
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from config import DISEASE_CONFIGS, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, RANDOM_STATE, MODEL_ZOO
from data_pipeline import load_raw, clean, build_preprocessor, get_feature_frame, get_label, fit_transform_to_df, transform_to_df
from cv_utils import (
    run_multimodel_oof, run_nested_model_selection, pooled_oof_metrics, fold_summary,
    official_nested_pooled_metrics,
)


def make_model(name: str):
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    if name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=300, max_depth=12, class_weight="balanced",
            n_jobs=-1, random_state=RANDOM_STATE,
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.08,
            subsample=0.9, colsample_bytree=0.9,
            objective="binary:logistic", eval_metric="logloss",
            n_jobs=-1, random_state=RANDOM_STATE,
        )
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=300, max_depth=-1, learning_rate=0.08,
            class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE, verbose=-1,
        )
    if name == "CatBoost":
        return CatBoostClassifier(
            iterations=300, depth=6, learning_rate=0.08,
            auto_class_weights="Balanced", random_state=RANDOM_STATE, verbose=False,
        )
    raise ValueError(name)


def train_disease(disease: str, n_splits: int = 5):
    print(f"\n===== Huấn luyện: {disease} (Stratified {n_splits}-Fold CV) =====")
    cfg = DISEASE_CONFIGS[disease]
    raw = load_raw(disease)
    df = clean(disease, raw)

    X = get_feature_frame(disease, df)
    y = get_label(disease, df)
    y_arr = y.values

    t_start = time.time()
    nested = run_nested_model_selection(
        X, y,
        build_preprocessor_fn=lambda: build_preprocessor(disease),
        make_model_fn=make_model, model_names=MODEL_ZOO,
        outer_splits=n_splits, inner_splits=3,
    )
    print(f"  (Đã chạy nested CV: outer={n_splits}, inner=3 cho {len(MODEL_ZOO)} thuật toán trong {time.time()-t_start:.1f}s)")

    # Full-data CV chỉ để chọn final algorithm trước khi refit deployment model.
    final_metrics_df = nested["final_metrics_df"]
    final_metrics_df["Nested Selection Count"] = pd.Series(nested["selection_counts"])
    final_metrics_df["Nested Outer ROC-AUC (Procedure)"] = nested["nested_metrics"]["Pooled Nested Outer ROC-AUC"]
    final_metrics_df["Nested Outer AP (Procedure)"] = nested["nested_metrics"]["Pooled Nested Outer Average Precision"]
    final_metrics_df["Nested Outer Brier (Procedure)"] = nested["nested_metrics"]["Pooled Nested Outer Brier Score"]
    final_metrics_df.to_csv(os.path.join(MODELS_DIR, f"{disease}_metrics_comparison.csv"))
    for name in MODEL_ZOO:
        print(f"  {name:<18} CV AUC={final_metrics_df.loc[name, 'Pooled OOF ROC-AUC']:.4f}")

    best_name = nested["final_candidate_name"]
    nested_prob = nested["selected_outer_oof_prob"]
    print(f"  --> Thuật toán cuối cùng (chọn bằng CV trên toàn bộ training data): {best_name}")
    print(f"  --> Ước lượng unbiased của QUY TRÌNH CHỌN MÔ HÌNH (nested outer OOF): {nested['nested_metrics']['Pooled Nested Outer ROC-AUC']:.4f}")

    # Refit deployment model trên 100% dữ liệu sau khi đã chọn thuật toán.
    preprocessor = build_preprocessor(disease)
    X_full_t = fit_transform_to_df(preprocessor, X)
    best_model = make_model(best_name)
    best_model.fit(X_full_t, y_arr)

    joblib.dump(preprocessor, os.path.join(MODELS_DIR, f"{disease}_preprocessor.pkl"))
    joblib.dump(best_model, os.path.join(MODELS_DIR, f"{disease}_best_model.pkl"))

    # Metrics CHÍNH THỨC (unbiased): tính trên xác suất Nested Outer OOF —
    # KHÔNG phải trên full-data CV dùng để chọn thuật toán (xem "metrics" cũ
    # bên dưới, giữ lại chỉ để tương thích ngược, LEGACY/NON-OFFICIAL).
    official_metrics = official_nested_pooled_metrics(y_arr, nested_prob)

    metadata = {
        "disease": disease,
        "label_vi": cfg["label_vi"],
        "best_model_name": best_name,
        "evaluation_method": f"Nested Stratified {n_splits}-Fold CV (outer={n_splits}, inner=3) for model selection; final model refit on 100% cleaned training data",
        "model_selection_method": "Inner 3-fold CV inside each outer fold for unbiased selection-procedure estimation; final candidate selected by full-data 5-fold CV before refit",
        "n_total": len(X),
        "n_splits": n_splits,
        "inner_splits": 3,
        "positive_rate": float(y.mean()),
        "nested_metrics": nested["nested_metrics"],
        "nested_selection_counts": nested["selection_counts"],
        # OFFICIAL: nguồn duy nhất nên dùng cho benchmark/model card/dashboard/
        # report — xem cv_utils.official_nested_metrics()/official_nested_pooled_metrics().
        "official_performance": {
            "source": "nested_cv_outer_oof",
            "is_official_performance": True,
            "evaluation_method": f"Nested Stratified {n_splits}-Fold CV (outer={n_splits}, inner=3)",
            "roc_auc": nested["nested_metrics"]["Pooled Nested Outer ROC-AUC"],
            "average_precision": nested["nested_metrics"]["Pooled Nested Outer Average Precision"],
            "brier_score": nested["nested_metrics"]["Pooled Nested Outer Brier Score"],
            **official_metrics,
        },
        # NON-OFFICIAL: full-data CV chỉ dùng để chọn thuật toán sẽ refit trên
        # 100% dữ liệu cho triển khai — KHÔNG phải ước lượng hiệu năng unbiased.
        "deployment_model_selection": {
            "source": "full_data_cv_for_deployment_selection",
            "is_official_performance": False,
            "note": "Full-data CV is used for final deployment model selection and is NOT an unbiased performance estimate.",
            "selected_algorithm": best_name,
            "full_data_cv_roc_auc": float(final_metrics_df.loc[best_name, "Pooled OOF ROC-AUC"]),
        },
        # LEGACY / NON-OFFICIAL — giữ lại để tương thích ngược với code cũ
        # (Dashboard/notebook chưa migrate). KHÔNG được dùng làm hiệu năng
        # chính thức của hệ thống (xem cv_utils.NestedCVArtifactError).
        "metrics": {k: v for k, v in final_metrics_df.loc[best_name].to_dict().items()},
    }
    with open(os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)

    extra_cols = [c for c in df.columns if c.startswith("shared_")]
    gender_col = cfg.get("gender_col")
    if gender_col and gender_col in df.columns and gender_col not in extra_cols:
        extra_cols.append(gender_col)

    oof_df = X.reset_index(drop=True).copy()
    for c in extra_cols:
        oof_df[c] = df[c].reset_index(drop=True)
    oof_df["y_true"] = y_arr
    oof_df["fold_id"] = nested["final_fold_assignment"]
    for name in MODEL_ZOO:
        oof_df[f"oof_prob_{name}"] = nested["final_oof_probs"][name]
    oof_df["nested_selected_prob"] = nested_prob
    oof_df["nested_selected_model"] = [nested["outer_fold_results"][fold]["selected_model"] for fold in nested["outer_fold_assignment"]]
    oof_df.to_csv(os.path.join(PROCESSED_DIR, f"{disease}_oof_predictions.csv"), index=False)

    with open(os.path.join(REPORTS_DIR, f"{disease}_cv_fold_details.json"), "w", encoding="utf-8") as f:
        json.dump({
            "disease": disease, "outer_splits": n_splits, "inner_splits": 3,
            "nested_metrics": nested["nested_metrics"],
            "selection_counts": nested["selection_counts"],
            "outer_fold_results": nested["outer_fold_results"],
        }, f, ensure_ascii=False, indent=2, default=str)

    # Mẫu đại diện chỉ để demo/SHAP, KHÔNG phải tập test giữ lại.
    _, X_demo, _, y_demo = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    X_demo.reset_index(drop=True).to_csv(os.path.join(PROCESSED_DIR, f"{disease}_demo_sample_X.csv"), index=False)
    y_demo.reset_index(drop=True).to_csv(os.path.join(PROCESSED_DIR, f"{disease}_demo_sample_y.csv"), index=False)

    df.to_csv(os.path.join(PROCESSED_DIR, f"{disease}_full_cleaned.csv"), index=False)

    return final_metrics_df


if __name__ == "__main__":
    all_metrics = {}
    for disease in DISEASE_CONFIGS:
        all_metrics[disease] = train_disease(disease)
    print("\nHoàn tất huấn luyện toàn bộ 4 bệnh bằng Stratified 5-Fold CV.")
