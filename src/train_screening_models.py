"""
train_screening_models.py
==========================
Track A — "Sàng lọc, không cần xét nghiệm máu": huấn luyện lại 5 mô hình cho
mỗi bệnh có khai báo `lab_features` trong config.py, nhưng LOẠI BỎ toàn bộ
đặc trưng cần xét nghiệm máu (cholesterol, glucose, HbA1c...) khỏi đầu vào —
chỉ dùng tuổi, BMI, huyết áp (đo bằng máy đo tại nhà/trạm y tế xã, không cần
lấy máu), và các câu hỏi về lối sống/tiền sử.

Mục tiêu: trả lời câu hỏi thực tiễn "mất bao nhiêu AUC khi bỏ xét nghiệm máu,
đổi lấy khả năng triển khai ở nơi không có phòng xét nghiệm?" — Track A dùng
làm bước sàng lọc sơ bộ, ai có nguy cơ cao mới cần đi xét nghiệm đầy đủ
(Track B — chính là các mô hình đã huấn luyện trong train_models.py).

CẬP NHẬT PHƯƠNG PHÁP: dùng Stratified 5-Fold CV (Out-Of-Fold) giống hệt
Track B (xem docstring đầu train_models.py) thay vì chia 80/20 một lần.

Kết quả lưu song song với Track B, dùng hậu tố "_screening":
  models/{disease}_screening_best_model.pkl
  models/{disease}_screening_preprocessor.pkl
  models/{disease}_screening_metrics_comparison.csv
  models/{disease}_screening_best_model_metadata.json
  data/processed/{disease}_screening_oof_predictions.csv
  reports/{disease}_screening_cv_fold_details.json

Chạy: python train_screening_models.py
"""
import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split

from config import DISEASE_CONFIGS, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, RANDOM_STATE, MODEL_ZOO
from data_pipeline import (
    load_raw, clean, build_preprocessor, get_feature_frame, get_label,
    get_screening_features, fit_transform_to_df,
)
from train_models import make_model
from cv_utils import (
    run_multimodel_oof, run_nested_model_selection, pooled_oof_metrics, fold_summary,
    official_nested_pooled_metrics, official_nested_metrics, NestedCVArtifactError,
)


def train_screening(disease: str, n_splits: int = 5):
    screening = get_screening_features(disease)
    if screening is None:
        print(f"[{disease}] Không khai báo lab_features -> bỏ qua (không có biến thể sàng lọc).")
        return None
    numeric, categorical = screening
    cfg = DISEASE_CONFIGS[disease]

    print(f"\n===== Huấn luyện Track A (Sàng lọc): {disease} (Stratified {n_splits}-Fold CV) =====")
    print(f"  Loại bỏ đặc trưng cần xét nghiệm: {cfg['lab_features']}")
    print(f"  Đặc trưng còn lại: {numeric + categorical}")

    raw = load_raw(disease)
    df = clean(disease, raw)
    X = get_feature_frame(disease, df, numeric, categorical)
    y = get_label(disease, df)
    y_arr = y.values

    nested = run_nested_model_selection(
        X, y,
        build_preprocessor_fn=lambda: build_preprocessor(disease, numeric, categorical),
        make_model_fn=make_model, model_names=MODEL_ZOO,
        outer_splits=n_splits, inner_splits=3,
    )

    metrics_df = nested["final_metrics_df"]
    metrics_df["Nested Selection Count"] = pd.Series(nested["selection_counts"])
    metrics_df["Nested Outer ROC-AUC (Procedure)"] = nested["nested_metrics"]["Pooled Nested Outer ROC-AUC"]
    metrics_df["Nested Outer AP (Procedure)"] = nested["nested_metrics"]["Pooled Nested Outer Average Precision"]
    metrics_df["Nested Outer Brier (Procedure)"] = nested["nested_metrics"]["Pooled Nested Outer Brier Score"]
    metrics_df.to_csv(os.path.join(MODELS_DIR, f"{disease}_screening_metrics_comparison.csv"))

    best_name = nested["final_candidate_name"]
    nested_prob = nested["selected_outer_oof_prob"]
    print(f"  --> Thuật toán cuối cùng (Track A): {best_name}")
    print(f"  --> Nested outer ROC-AUC của quy trình chọn model: {nested['nested_metrics']['Pooled Nested Outer ROC-AUC']:.4f}")

    preprocessor = build_preprocessor(disease, numeric, categorical)
    X_full_t = fit_transform_to_df(preprocessor, X)
    best_model = make_model(best_name)
    best_model.fit(X_full_t, y_arr)

    joblib.dump(preprocessor, os.path.join(MODELS_DIR, f"{disease}_screening_preprocessor.pkl"))
    joblib.dump(best_model, os.path.join(MODELS_DIR, f"{disease}_screening_best_model.pkl"))

    # So sánh Track A (sàng lọc) vs Track B (đầy đủ) PHẢI dùng CÙNG loại số
    # liệu (nested vs nested) ở cả 2 vế — KHÔNG được lấy nested của bên này và
    # legacy của bên kia (sai lệch đã phát hiện ở bản trước). KHÔNG silently
    # fallback: nếu Track B chưa có artifact nested, để None và ghi rõ lý do
    # thay vì âm thầm dùng số liệu legacy.
    full_track_official_auc = None
    full_track_status = "missing"
    full_metadata_path = os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json")
    if os.path.exists(full_metadata_path):
        with open(full_metadata_path, encoding="utf-8") as f:
            full_meta = json.load(f)
        try:
            full_track_official_auc = official_nested_metrics(full_meta)["roc_auc"]
            full_track_status = "ok"
        except NestedCVArtifactError:
            full_track_status = "full_track_missing_nested_artifacts"

    official_metrics = official_nested_pooled_metrics(y_arr, nested_prob)

    metadata = {
        "disease": disease, "track": "screening",
        "label_vi": cfg["label_vi"],
        "best_model_name": best_name,
        "evaluation_method": f"Nested Stratified {n_splits}-Fold CV (outer={n_splits}, inner=3) for model selection; final model refit on 100% cleaned training data",
        "model_selection_method": "Inner 3-fold CV within each outer fold; final candidate selected by full-data CV before refit",
        "excluded_lab_features": cfg["lab_features"],
        "n_total": len(X), "n_splits": n_splits, "inner_splits": 3,
        "positive_rate": float(y.mean()),
        "nested_metrics": nested["nested_metrics"],
        "nested_selection_counts": nested["selection_counts"],
        "official_performance": {
            "source": "nested_cv_outer_oof",
            "is_official_performance": True,
            "evaluation_method": f"Nested Stratified {n_splits}-Fold CV (outer={n_splits}, inner=3)",
            "roc_auc": nested["nested_metrics"]["Pooled Nested Outer ROC-AUC"],
            "average_precision": nested["nested_metrics"]["Pooled Nested Outer Average Precision"],
            "brier_score": nested["nested_metrics"]["Pooled Nested Outer Brier Score"],
            **official_metrics,
        },
        "deployment_model_selection": {
            "source": "full_data_cv_for_deployment_selection",
            "is_official_performance": False,
            "note": "Full-data CV is used for final deployment model selection and is NOT an unbiased performance estimate.",
            "selected_algorithm": best_name,
            "full_data_cv_roc_auc": float(metrics_df.loc[best_name, "Pooled OOF ROC-AUC"]),
        },
        # LEGACY / NON-OFFICIAL — giữ để tương thích ngược.
        "metrics": {k: v for k, v in metrics_df.loc[best_name].to_dict().items()},
        "full_track_status": full_track_status,
        "full_track_official_nested_auc": full_track_official_auc,
        "auc_gap_vs_full": (
            (full_track_official_auc - nested["nested_metrics"]["Pooled Nested Outer ROC-AUC"])
            if full_track_official_auc is not None else None
        ),
    }
    with open(os.path.join(MODELS_DIR, f"{disease}_screening_best_model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2, default=str)

    oof_df = X.reset_index(drop=True).copy()
    oof_df["y_true"] = y_arr
    oof_df["fold_id"] = nested["final_fold_assignment"]
    for name in MODEL_ZOO:
        oof_df[f"oof_prob_{name}"] = nested["final_oof_probs"][name]
    oof_df["nested_selected_prob"] = nested["selected_outer_oof_prob"]
    oof_df["nested_selected_model"] = [nested["outer_fold_results"][fold]["selected_model"] for fold in nested["outer_fold_assignment"]]
    oof_df.to_csv(os.path.join(PROCESSED_DIR, f"{disease}_screening_oof_predictions.csv"), index=False)

    with open(os.path.join(REPORTS_DIR, f"{disease}_screening_cv_fold_details.json"), "w", encoding="utf-8") as f:
        json.dump({"disease": disease, "outer_splits": n_splits, "inner_splits": 3,
                   "nested_metrics": nested["nested_metrics"],
                   "selection_counts": nested["selection_counts"],
                   "outer_fold_results": nested["outer_fold_results"]}, f,
                   ensure_ascii=False, indent=2, default=str)

    # Mẫu đại diện cho demo/SHAP — KHÔNG phải tập test giữ lại (xem ghi chú ở train_models.py)
    _, X_demo, _, y_demo = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    X_demo.reset_index(drop=True).to_csv(os.path.join(PROCESSED_DIR, f"{disease}_screening_demo_sample_X.csv"), index=False)
    y_demo.reset_index(drop=True).to_csv(os.path.join(PROCESSED_DIR, f"{disease}_screening_demo_sample_y.csv"), index=False)

    if full_track_official_auc is not None:
        # Nested vs Nested — so sánh đúng loại, không lệch chuẩn như bản trước.
        gap = full_track_official_auc - nested["nested_metrics"]["Pooled Nested Outer ROC-AUC"]
        print(f"  So với Track B (đầy đủ, Nested Outer AUC={full_track_official_auc:.4f}): chênh lệch {gap:+.4f}")
    else:
        print(f"  [Track A/B comparison bỏ qua: {full_track_status} — chạy train_models.py cho '{disease}' trước]")

    return metadata


if __name__ == "__main__":
    for disease in DISEASE_CONFIGS:
        train_screening(disease)
