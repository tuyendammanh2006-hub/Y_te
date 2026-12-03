"""
cv_utils.py
===========
Tiện ích dùng chung cho việc đánh giá bằng STRATIFIED 5-FOLD CROSS-VALIDATION
(Out-Of-Fold), THAY THẾ cho cách chia train/test 80/20 một lần duy nhất trước
đây. Áp dụng cho cả Track A (sàng lọc) và Track B (đầy đủ), trong cả
train_models.py và train_screening_models.py.

Vì sao đổi phương pháp đánh giá:
  - Chia 1 lần 80/20 chỉ cho MỘT ước lượng hiệu năng, có thể may/rủi tùy vào
    đúng những dòng nào rơi vào tập test.
  - 5-Fold CV cho MỖI bệnh nhân trong toàn bộ dữ liệu đều được dự đoán đúng 1
    lần bởi một mô hình KHÔNG nhìn thấy họ lúc huấn luyện (out-of-fold) — vừa
    dùng được 100% dữ liệu để đánh giá, vừa không có rò rỉ.

Nguyên tắc chống rò rỉ dữ liệu QUAN TRỌNG NHẤT ở đây: preprocessor (imputer,
scaler, one-hot encoder) được FIT LẠI TỪ ĐẦU bên trong MỖI fold, chỉ trên phần
train của fold đó. Không bao giờ dùng preprocessor đã fit trên toàn bộ dữ liệu
để tạo ra các fold — nếu làm vậy, thống kê (mean/std/danh mục one-hot) của các
dòng ở fold test đã "rò rỉ" vào bước tiền xử lý.

Mô hình triển khai cuối cùng (best_model.pkl) được huấn luyện lại trên 100%
dữ liệu SAU KHI đã chọn xong thuật toán tốt nhất bằng CV — đây là thực hành
chuẩn: CV dùng để ƯỚC LƯỢNG hiệu năng tổng quát hoá một cách trung thực, mô
hình cuối dùng toàn bộ dữ liệu có sẵn để tối đa hoá chất lượng khi triển khai.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, confusion_matrix, balanced_accuracy_score,
    average_precision_score, brier_score_loss,
)

from config import RANDOM_STATE, MODEL_ZOO


def run_multimodel_oof(X, y, build_preprocessor_fn, make_model_fn,
                        model_names=None, n_splits=5, random_state=RANDOM_STATE):
    """Chạy Stratified K-Fold CV cho NHIỀU thuật toán, dùng CHUNG một cách
    chia fold (cùng 1 StratifiedKFold, cùng random_state) — điều kiện bắt
    buộc để so sánh cặp (McNemar/DeLong) giữa 2 thuật toán là công bằng, vì
    cả 2 đều được đánh giá trên đúng cùng những dòng dữ liệu ở mỗi fold.

    Tham số:
      X, y: toàn bộ dữ liệu (đặc trưng thô, CHƯA transform)
      build_preprocessor_fn: hàm không tham số, trả về 1 ColumnTransformer
                              MỚI (chưa fit) mỗi lần gọi
      make_model_fn: hàm nhận tên thuật toán, trả về 1 model MỚI (chưa fit)

    Trả về (oof_probs, fold_assignment, fold_metrics):
      oof_probs: dict {model_name: np.array shape (N,)} — xác suất dự đoán
                 out-of-fold cho từng thuật toán
      fold_assignment: np.array shape (N,) — fold id (0..n_splits-1) mà mỗi
                        dòng thuộc về khi làm tập test
      fold_metrics: dict {model_name: [ {fold, n_test, roc_auc,
                    average_precision, f1, brier_score}, ... x n_splits ]}
    """
    model_names = model_names or MODEL_ZOO
    y_arr = y.values if hasattr(y, "values") else np.asarray(y)
    n = len(y_arr)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    fold_assignment = np.full(n, -1, dtype=int)
    oof_probs = {name: np.zeros(n) for name in model_names}
    fold_metrics = {name: [] for name in model_names}

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y_arr)):
        fold_assignment[test_idx] = fold_idx
        X_train_f = X.iloc[train_idx]
        X_test_f = X.iloc[test_idx]
        y_train_f = y_arr[train_idx]
        y_test_f = y_arr[test_idx]

        # Fit preprocessor MỚI, CHỈ trên phần train của fold này (chống rò rỉ)
        preprocessor_f = build_preprocessor_fn()
        X_train_t = preprocessor_f.fit_transform(X_train_f)
        X_test_t = preprocessor_f.transform(X_test_f)
        if hasattr(X_train_t, "toarray"):
            X_train_t = X_train_t.toarray()
        if hasattr(X_test_t, "toarray"):
            X_test_t = X_test_t.toarray()

        for name in model_names:
            model = make_model_fn(name)
            model.fit(X_train_t, y_train_f)
            prob = model.predict_proba(X_test_t)[:, 1]
            pred = (prob >= 0.5).astype(int)

            oof_probs[name][test_idx] = prob
            fold_metrics[name].append({
                "fold": fold_idx + 1,
                "n_test": int(len(test_idx)),
                "roc_auc": float(roc_auc_score(y_test_f, prob)),
                "average_precision": float(average_precision_score(y_test_f, prob)),
                "f1": float(f1_score(y_test_f, pred, zero_division=0)),
                "brier_score": float(brier_score_loss(y_test_f, prob)),
            })

    return oof_probs, fold_assignment, fold_metrics


def pooled_oof_metrics(y_true, oof_prob):
    """Metrics tổng hợp trên TOÀN BỘ N dòng, mỗi dòng dùng đúng xác suất
    out-of-fold của nó (không dòng nào được dự đoán bởi mô hình đã nhìn thấy
    nó lúc huấn luyện) — đây là điều làm cho các con số này ĐÁNG TIN CẬY
    tương đương một tập test giữ lại, nhưng dùng được 100% cỡ mẫu."""
    y_true = np.asarray(y_true)
    y_pred = (oof_prob >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "Test Accuracy": accuracy_score(y_true, y_pred),
        "Test Precision": precision_score(y_true, y_pred, zero_division=0),
        "Test Recall (Sensitivity)": recall_score(y_true, y_pred, zero_division=0),
        "Test F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "Pooled OOF ROC-AUC": roc_auc_score(y_true, oof_prob),
        "Test MCC": matthews_corrcoef(y_true, y_pred),
        "Test Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "Confusion Matrix": cm,
    }


class NestedCVArtifactError(RuntimeError):
    """Ném ra khi thiếu/chưa có artifact Nested CV chính thức.

    QUY TẮC BẮT BUỘC (audit 2026-refactor): mọi module downstream cần "hiệu
    năng chính thức" của hệ thống (advanced_evaluation, model_diagnostics,
    model_card, patient_report, dashboard, benchmark) PHẢI đi qua
    official_nested_metrics()/official_nested_pooled_metrics() bên dưới,
    KHÔNG được tự đọc thẳng meta["metrics"]["Pooled OOF ROC-AUC"] rồi coi đó
    là số liệu chính thức — con số đó đến từ run_multimodel_oof() trên toàn
    bộ dữ liệu, dùng CHỈ để CHỌN thuật toán triển khai (final_candidate_name),
    và mang thiên lệch lựa chọn hậu nghiệm (chọn max của 5 ước lượng CV) —
    đúng loại thiên lệch mà Nested CV được thiết kế để loại bỏ.

    KHÔNG được silently fallback về con số cũ khi thiếu artifact nested —
    phải raise lỗi này để người gọi biết cần rerun train_models.py /
    train_screening_models.py bằng pipeline nested CV hiện tại.
    """


def official_nested_metrics(meta: dict) -> dict:
    """Điểm truy cập DUY NHẤT cho "hiệu năng chính thức" (unbiased) của một
    bệnh/track, đọc từ 1 best_model_metadata.json (hoặc
    *_screening_best_model_metadata.json) đã load.

    Trả về AUC/AP/Brier ước lượng KHÔNG thiên lệch của quy trình chọn mô hình
    (Nested Outer OOF) — đây là con số PHẢI dùng trong mọi báo cáo/benchmark/
    model card/dashboard tuyên bố "mô hình này đạt hiệu năng X".
    """
    nm = meta.get("nested_metrics")
    if not nm or "Pooled Nested Outer ROC-AUC" not in nm:
        raise NestedCVArtifactError(
            f"Nested CV artifacts not found for disease='{meta.get('disease')}' "
            f"track='{meta.get('track', 'full')}'. Run training "
            "(train_models.py / train_screening_models.py) with the current "
            "nested-CV pipeline before generating official metrics/benchmark."
        )
    return {
        "roc_auc": nm["Pooled Nested Outer ROC-AUC"],
        "average_precision": nm["Pooled Nested Outer Average Precision"],
        "brier_score": nm["Pooled Nested Outer Brier Score"],
        "outer_roc_auc_mean": nm.get("Outer ROC-AUC Mean"),
        "outer_roc_auc_std": nm.get("Outer ROC-AUC Std"),
        "outer_splits": meta.get("n_splits"),
        "inner_splits": meta.get("inner_splits"),
        "selected_algorithm": meta.get("best_model_name"),
        "selection_counts": meta.get("nested_selection_counts"),
        "evaluation_method": meta.get("evaluation_method"),
        "source": "nested_cv_outer_oof",
        "is_official_performance": True,
    }


def official_nested_pooled_metrics(y_true, nested_selected_prob) -> dict:
    """Metrics đầy đủ tại ngưỡng 0.5 (Accuracy/Precision/Recall/F1/MCC/
    Balanced Accuracy/Confusion Matrix) tính TRÊN xác suất Nested Outer OOF
    (cột nested_selected_prob trong {disease}_oof_predictions.csv) — bản
    thay thế CHÍNH THỨC cho pooled_oof_metrics() (vốn được gọi trên
    run_multimodel_oof, không phải nested) khi cần báo cáo "hiệu năng hệ
    thống" thay vì chỉ dùng để chọn thuật toán."""
    y_true = np.asarray(y_true)
    if np.isnan(nested_selected_prob).any():
        raise NestedCVArtifactError(
            "nested_selected_prob chứa NaN — mọi dòng phải được dự đoán đúng "
            "1 lần bởi outer fold. Kiểm tra lại run_nested_model_selection()."
        )
    m = pooled_oof_metrics(y_true, nested_selected_prob)
    m["Nested Outer ROC-AUC"] = m.pop("Pooled OOF ROC-AUC")
    m["source"] = "nested_cv_outer_oof"
    m["is_official_performance"] = True
    return m


def fold_summary(fold_metrics_for_model):
    """Rút gọn list per-fold metrics của 1 thuật toán thành mean ± std. Đặt
    tên cột theo quy ước Title Case giống các cột "Test ..." khác trong
    metrics_comparison.csv để Dashboard không cần đổi tên cột hiển thị."""
    fdf = pd.DataFrame(fold_metrics_for_model)
    return {
        "CV ROC-AUC (Mean)": float(fdf["roc_auc"].mean()),
        "CV ROC-AUC (Std)": float(fdf["roc_auc"].std()),
        "CV Average Precision (Mean)": float(fdf["average_precision"].mean()),
        "CV Average Precision (Std)": float(fdf["average_precision"].std()),
        "CV F1-Score (Mean)": float(fdf["f1"].mean()),
        "CV F1-Score (Std)": float(fdf["f1"].std()),
        "CV Brier Score (Mean)": float(fdf["brier_score"].mean()),
        "CV Brier Score (Std)": float(fdf["brier_score"].std()),
    }


def run_nested_model_selection(
    X, y, build_preprocessor_fn, make_model_fn,
    model_names=None, outer_splits=5, inner_splits=3,
    random_state=RANDOM_STATE,
):
    """Nested CV dành cho model selection không bias.

    Outer fold chỉ dùng để đánh giá quy trình chọn mô hình. Trong mỗi outer
    fold, inner CV chọn thuật toán tốt nhất chỉ từ outer-training data. Sau đó
    thuật toán được chọn được fit lại trên toàn bộ outer-training data và chỉ
    dự đoán outer-validation data.

    Trả về:
      - selected_outer_oof_prob: 1 xác suất OOF/sample từ mô hình được chọn
        trong outer fold tương ứng (đây là estimate chính cho model-selection
        procedure, không phải pooled OOF sau khi chọn global winner).
      - outer_fold_assignment
      - outer_fold_results: chi tiết model được chọn + inner score + outer score
      - selection_counts
      - final_candidate_name: model được chọn sau một vòng CV trên toàn bộ X/y,
        dùng cho final refit/deployment artifact. Điểm của model cuối KHÔNG được
        dùng làm nested unbiased estimate.
      - final_candidate_metrics: metrics comparison từ full-data CV.
    """
    model_names = model_names or MODEL_ZOO
    y_arr = y.values if hasattr(y, "values") else np.asarray(y)
    skf_outer = StratifiedKFold(
        n_splits=outer_splits, shuffle=True, random_state=random_state
    )
    n = len(y_arr)
    selected_outer_oof_prob = np.full(n, np.nan, dtype=float)
    outer_fold_assignment = np.full(n, -1, dtype=int)
    outer_results = []
    selection_counts = {name: 0 for name in model_names}

    for outer_idx, (outer_train_idx, outer_test_idx) in enumerate(
        skf_outer.split(X, y_arr), start=1
    ):
        X_outer_train = X.iloc[outer_train_idx]
        X_outer_test = X.iloc[outer_test_idx]
        y_outer_train = y_arr[outer_train_idx]
        y_outer_test = y_arr[outer_test_idx]

        # INNER CV: chỉ trên outer-training data.
        inner_skf = StratifiedKFold(
            n_splits=inner_splits,
            shuffle=True,
            random_state=random_state + outer_idx,
        )
        inner_scores = {name: [] for name in model_names}
        for inner_idx, (inner_train_rel, inner_val_rel) in enumerate(
            inner_skf.split(X_outer_train, y_outer_train)
        ):
            X_inner_train = X_outer_train.iloc[inner_train_rel]
            X_inner_val = X_outer_train.iloc[inner_val_rel]
            y_inner_train = y_outer_train[inner_train_rel]
            y_inner_val = y_outer_train[inner_val_rel]

            preprocessor = build_preprocessor_fn()
            X_inner_train_t = preprocessor.fit_transform(X_inner_train)
            X_inner_val_t = preprocessor.transform(X_inner_val)
            if hasattr(X_inner_train_t, "toarray"):
                X_inner_train_t = X_inner_train_t.toarray()
            if hasattr(X_inner_val_t, "toarray"):
                X_inner_val_t = X_inner_val_t.toarray()

            for name in model_names:
                model = make_model_fn(name)
                model.fit(X_inner_train_t, y_inner_train)
                prob = model.predict_proba(X_inner_val_t)[:, 1]
                inner_scores[name].append(roc_auc_score(y_inner_val, prob))

        inner_mean = {name: float(np.mean(scores)) for name, scores in inner_scores.items()}
        selected_name = max(inner_mean, key=inner_mean.get)
        selection_counts[selected_name] += 1

        # Refit only selected candidate on the complete outer-training fold.
        outer_preprocessor = build_preprocessor_fn()
        X_outer_train_t = outer_preprocessor.fit_transform(X_outer_train)
        X_outer_test_t = outer_preprocessor.transform(X_outer_test)
        if hasattr(X_outer_train_t, "toarray"):
            X_outer_train_t = X_outer_train_t.toarray()
        if hasattr(X_outer_test_t, "toarray"):
            X_outer_test_t = X_outer_test_t.toarray()
        selected_model = make_model_fn(selected_name)
        selected_model.fit(X_outer_train_t, y_outer_train)
        outer_prob = selected_model.predict_proba(X_outer_test_t)[:, 1]

        selected_outer_oof_prob[outer_test_idx] = outer_prob
        outer_fold_assignment[outer_test_idx] = outer_idx - 1
        outer_results.append({
            "outer_fold": outer_idx,
            "n_test": int(len(outer_test_idx)),
            "selected_model": selected_name,
            "inner_mean_auc": inner_mean,
            "selected_inner_auc": inner_mean[selected_name],
            "outer_auc": float(roc_auc_score(y_outer_test, outer_prob)),
            "outer_average_precision": float(average_precision_score(y_outer_test, outer_prob)),
            "outer_brier_score": float(brier_score_loss(y_outer_test, outer_prob)),
        })

    # Vòng CV toàn bộ dữ liệu chỉ để quyết định thuật toán cuối cùng sẽ refit
    # trên 100% dữ liệu. Metric này KHÔNG được dùng làm unbiased estimate.
    final_oof_probs, final_fold_assignment, final_fold_metrics = run_multimodel_oof(
        X, y,
        build_preprocessor_fn=build_preprocessor_fn,
        make_model_fn=make_model_fn,
        model_names=model_names,
        n_splits=outer_splits,
        random_state=random_state,
    )
    final_rows = []
    for name in model_names:
        m = pooled_oof_metrics(y_arr, final_oof_probs[name])
        m.update(fold_summary(final_fold_metrics[name]))
        m["Model"] = name
        final_rows.append(m)
    final_metrics_df = pd.DataFrame(final_rows).set_index("Model")
    final_candidate_name = final_metrics_df["Pooled OOF ROC-AUC"].idxmax()

    nested_auc = float(roc_auc_score(y_arr, selected_outer_oof_prob))
    nested_ap = float(average_precision_score(y_arr, selected_outer_oof_prob))
    nested_brier = float(brier_score_loss(y_arr, selected_outer_oof_prob))

    return {
        "selected_outer_oof_prob": selected_outer_oof_prob,
        "outer_fold_assignment": outer_fold_assignment,
        "outer_fold_results": outer_results,
        "selection_counts": selection_counts,
        "nested_metrics": {
            "Pooled Nested Outer ROC-AUC": nested_auc,
            "Pooled Nested Outer Average Precision": nested_ap,
            "Pooled Nested Outer Brier Score": nested_brier,
            "Outer ROC-AUC Mean": float(np.mean([r["outer_auc"] for r in outer_results])),
            "Outer ROC-AUC Std": float(np.std([r["outer_auc"] for r in outer_results], ddof=1)),
        },
        "final_candidate_name": final_candidate_name,
        "final_metrics_df": final_metrics_df,
        "final_oof_probs": final_oof_probs,
        "final_fold_assignment": final_fold_assignment,
        "final_fold_metrics": final_fold_metrics,
    }
