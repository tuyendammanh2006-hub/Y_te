"""
advanced_evaluation.py
======================
Bổ sung theo góp ý phản biện NCKH: đánh giá không chỉ dừng ở Accuracy/AUC mà
còn phải chứng minh mô hình ĐÁNG TIN CẬY và có Ý NGHĨA THỐNG KÊ. Module này
thực hiện 11 nội dung (đã mở rộng nhiều lần so với bản gốc 5 nội dung):

  1. Calibration Curve + Brier Score  — xác suất dự đoán có đáng tin không?
  2. Error Analysis theo phân nhóm    — mô hình sai nhiều ở nhóm nào? vì sao?
  3. Kiểm định thống kê (McNemar, có hiệu chỉnh Bonferroni) — 2 mô hình tốt
     nhất có KHÁC NHAU thật không (tại 1 ngưỡng phân loại cố định)?
  3b. DeLong Test — so sánh trực tiếp 2 giá trị AUC dựa trên TOÀN BỘ đường
     cong ROC (chuẩn mực hơn McNemar cho câu hỏi "AUC A khác AUC B không?").
  3c. Precision-Recall Curve + Average Precision — bổ sung ROC-AUC vì dữ
     liệu mất cân bằng nhãn, PR phản ánh đúng hơn hiệu năng trên lớp thiểu số.
  4. Ablation Study (đơn seed + đa seed 5 lần lặp) — từng thành phần đóng
     góp bao nhiêu? Kết quả có ổn định qua các lần chia tập khác nhau không?
  5. So sánh với nghiên cứu đã công bố (Benchmark) — mô hình đứng ở đâu?
  6. Fairness Analysis — công bằng giữa các nhóm giới tính/độ tuổi
  7. Fairness Mitigation — thử nghiệm hiệu chỉnh ngưỡng theo nhóm (proof-of-concept)
  8. Robustness Analysis — ổn định trước nhiễu dữ liệu (perturbation test)
  9. Bootstrap CI — khoảng tin cậy 95% cho ROC-AUC, Brier Score, VÀ F1-Score
     (không chỉ 1 chỉ số, thay vì chỉ báo 1 điểm số cho mỗi chỉ số)

Chạy: python advanced_evaluation.py
"""
import os
import json
import numpy as np
import pandas as pd
import joblib
from scipy.stats import chi2, norm
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    brier_score_loss, roc_auc_score, recall_score, accuracy_score,
    precision_recall_curve, average_precision_score, f1_score,
)
from sklearn.linear_model import LogisticRegression

from config import DISEASE_CONFIGS, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, RANDOM_STATE
from data_pipeline import load_raw, clean, build_preprocessor, get_feature_frame, get_label, fit_transform_to_df, transform_to_df
from train_models import make_model
from explain import shap_interaction_summary
from cv_utils import run_multimodel_oof, official_nested_metrics, NestedCVArtifactError


# ---------------------------------------------------------------------------
# 0. Đọc dữ liệu OOF (Out-Of-Fold) đã được train_models.py tính sẵn bằng
#    Stratified 5-Fold CV — THAY THẾ hoàn toàn cho việc tái tạo 1 tập test
#    80/20 cố định (rebuild_split_with_shared) của phiên bản trước. Toàn bộ
#    các hàm phân tích bên dưới giờ dùng CHUNG một nguồn dữ liệu duy nhất
#    này, đảm bảo nhất quán và tránh phải huấn luyện lại mô hình nhiều lần.
# ---------------------------------------------------------------------------
def load_oof_data(disease):
    """Trả về (df, y_true, oof_probs, extra_cols):
      df: toàn bộ dữ liệu (đặc trưng thô + cột shared_*/gender + y_true +
          fold_id + oof_prob_<TênMôHình> cho cả 5 thuật toán +
          nested_selected_prob/nested_selected_model)
      y_true: np.array nhãn thật (N,)
      oof_probs: dict {model_name: np.array (N,)} — xác suất OOF full-data CV
          per-thuật-toán. LEGACY/NON-OFFICIAL: chỉ hợp lệ để SO SÁNH thuật
          toán A vs B (McNemar/DeLong, cùng 1 cách chia fold) — KHÔNG phải
          hiệu năng chính thức của hệ thống (thiên lệch chọn best-of-5 hậu
          nghiệm). Dùng official_oof_prob(disease) cho hiệu năng chính thức.
      extra_cols: danh sách cột shared_*/gender dùng để nhóm phân tích lỗi/công bằng
    """
    path = os.path.join(PROCESSED_DIR, f"{disease}_oof_predictions.csv")
    df = pd.read_csv(path)
    y_true = df["y_true"].values
    oof_probs = {c[len("oof_prob_"):]: df[c].values for c in df.columns if c.startswith("oof_prob_")}

    cfg = DISEASE_CONFIGS[disease]
    extra_cols = [c for c in df.columns if c.startswith("shared_")]
    gender_col = cfg.get("gender_col")
    if gender_col and gender_col in df.columns and gender_col not in extra_cols:
        extra_cols.append(gender_col)
    return df, y_true, oof_probs, extra_cols


def official_oof_prob(disease):
    """Xác suất CHÍNH THỨC (Nested Outer OOF) cho MỌI phân tích chuyên sâu
    (Calibration, Error Analysis, PR Curve, Fairness, Fairness Mitigation,
    Robustness reference, Bootstrap CI, Conformal, DCA, Benchmark). Điểm
    truy cập DUY NHẤT nên dùng khi câu hỏi là "hệ thống đáng tin đến đâu" —
    khác với oof_probs[algo] (legacy) chỉ dùng để so sánh 2 thuật toán.

    FAIL LOUDLY (NestedCVArtifactError) nếu chưa có cột nested_selected_prob
    trong {disease}_oof_predictions.csv — KHÔNG silently fallback về
    oof_prob_<best_name>.
    """
    path = os.path.join(PROCESSED_DIR, f"{disease}_oof_predictions.csv")
    df = pd.read_csv(path)
    if "nested_selected_prob" not in df.columns:
        raise NestedCVArtifactError(
            f"'{disease}_oof_predictions.csv' không có cột nested_selected_prob "
            "(artifact predate pipeline Nested CV hiện tại). Chạy lại "
            "train_models.py/train_screening_models.py trước khi chạy "
            "advanced_evaluation.py."
        )
    prob = df["nested_selected_prob"].values
    if pd.isna(prob).any():
        raise NestedCVArtifactError(
            f"nested_selected_prob của '{disease}' có giá trị NaN — mọi dòng "
            "phải được 1 outer fold dự đoán đúng 1 lần."
        )
    return prob, df["y_true"].values, df.get("nested_selected_model")


def _best_second_names(disease):
    """LEGACY/COMPARISON-ONLY: xếp hạng 5 thuật toán bằng full-data CV
    (không nested) — hợp lệ CHỈ để so sánh cặp thuật toán (McNemar, DeLong)
    vì cả 5 dùng chung 1 cách chia fold. KHÔNG dùng làm "hiệu năng chính
    thức" của hệ thống — dùng official_oof_prob()/
    cv_utils.official_nested_metrics() cho việc đó."""
    metrics_df = pd.read_csv(os.path.join(MODELS_DIR, f"{disease}_metrics_comparison.csv"), index_col="Model")
    ranked = metrics_df["Pooled OOF ROC-AUC"].sort_values(ascending=False)
    return ranked.index[0], ranked.index[1], metrics_df


# ---------------------------------------------------------------------------
# 1. CALIBRATION CURVE + BRIER SCORE
# ---------------------------------------------------------------------------
def calibration_analysis(disease):
    y_prob, y_true, _ = official_oof_prob(disease)

    brier = brier_score_loss(y_true, y_prob)
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")

    return {
        "disease": disease,
        "source": "nested_cv_outer_oof",
        "brier_score": float(brier),
        "mean_predicted_prob": [float(x) for x in mean_pred],
        "fraction_of_positives": [float(x) for x in frac_pos],
        "interpretation": (
            "Brier Score càng gần 0 càng đáng tin cậy (0 = hoàn hảo, 0.25 = mức "
            "của một mô hình đoán đồng xác suất 50% cho mọi ca)."
        ),
    }


# ---------------------------------------------------------------------------
# 2. ERROR ANALYSIS THEO PHÂN NHÓM (tuổi, BMI)
# ---------------------------------------------------------------------------
def _clinical_error_interpretation(disease, by_age, by_bmi):
    """Sinh diễn giải Y KHOA cho Error Analysis — không chỉ mô tả số liệu mà
    đối chiếu HƯỚNG chênh lệch thực tế quan sát được với kiến thức dịch tễ
    học/lâm sàng đã biết về từng bệnh. Ngưỡng 0,03 (3 điểm %) được coi là
    chênh lệch đáng bàn — dưới mức này coi là nhiễu ngẫu nhiên, không diễn
    giải quá mức."""
    notes = []
    GAP_THRESHOLD = 0.03

    if by_age and len(by_age) >= 2:
        worst = max(by_age, key=lambda r: r["fn_rate"])
        best = min(by_age, key=lambda r: r["fn_rate"])
        gap = worst["fn_rate"] - best["fn_rate"]
        if gap >= GAP_THRESHOLD:
            if disease == "hypertension_nhanes" and worst["age_group"] == "<40 tuổi":
                notes.append(
                    f"**Theo tuổi:** mô hình bỏ sót (FN) bệnh nhân tăng huyết áp ở nhóm <40 tuổi "
                    f"nhiều hơn hẳn nhóm >60 tuổi (FNR {worst['fn_rate']*100:.1f}% so với "
                    f"{best['fn_rate']*100:.1f}%). Khớp với dịch tễ học: tỉ lệ tăng huyết áp tăng "
                    "mạnh theo tuổi (xơ cứng thành mạch tích lũy dần), nên mô hình học được \"tuổi "
                    "cao → nguy cơ cao\" như một tín hiệu mạnh — nhạy tốt ở người cao tuổi nhưng kém "
                    "nhạy hơn ở người trẻ. **Ý nghĩa lâm sàng:** người trẻ bị tăng huyết áp (thường "
                    "do nguyên nhân thứ phát — bệnh thận, di truyền, béo phì sớm — khác cơ chế với "
                    "tăng huyết áp do tuổi già) lại chính là nhóm hưởng lợi nhiều nhất từ phát hiện "
                    "sớm (trước khi tổn thương cơ quan đích tích lũy nhiều năm), nhưng cũng là nhóm "
                    "mô hình dễ bỏ sót nhất — cần lưu ý khi diễn giải kết quả cho bệnh nhân trẻ."
                )
            elif disease == "cardio" and worst["age_group"] == "40-60 tuổi":
                notes.append(
                    f"**Theo tuổi:** FN Rate cao nhất ở nhóm 40-60 tuổi ({worst['fn_rate']*100:.1f}%), "
                    f"cao hơn cả nhóm >60 tuổi ({best['fn_rate']*100:.1f}%) — KHÔNG đơn điệu tăng theo "
                    "tuổi như trực giác có thể nghĩ. Về lâm sàng, đây là hợp lý: nhóm 40-60 là giai "
                    "đoạn bệnh tim mạch thường ở dạng \"cận lâm sàng\" (yếu tố nguy cơ đã tích lũy "
                    "nhưng triệu chứng/dấu hiệu chưa rõ rệt như ở người lớn tuổi có bệnh đã tiến "
                    "triển), khiến ranh giới có/không bệnh mờ hơn và khó phân loại hơn cho MỌI mô "
                    "hình, không riêng gì thuật toán này — đây chính là nhóm tuổi mà tầm soát tim "
                    "mạch chủ động thường được khuyến nghị nhất trong y văn."
                )
            else:
                notes.append(
                    f"**Theo tuổi:** FN Rate chênh lệch đáng kể giữa các nhóm tuổi (cao nhất ở "
                    f"{worst['age_group']}: {worst['fn_rate']*100:.1f}%, thấp nhất ở {best['age_group']}: "
                    f"{best['fn_rate']*100:.1f}%) — cần xem xét thêm yếu tố lâm sàng đặc thù của nhóm "
                    "tuổi này khi diễn giải kết quả, tránh áp dụng ngưỡng cảnh báo đồng nhất cho mọi độ tuổi."
                )

    if by_bmi and len(by_bmi) >= 2:
        worst = max(by_bmi, key=lambda r: r["fn_rate"])
        best = min(by_bmi, key=lambda r: r["fn_rate"])
        gap = worst["fn_rate"] - best["fn_rate"]
        if gap >= GAP_THRESHOLD:
            if disease == "cardio" and "bình thường" in worst["bmi_group"]:
                notes.append(
                    f"**Theo BMI:** FN Rate cao nhất ở nhóm BMI bình thường ({worst['fn_rate']*100:.1f}%), "
                    f"thấp nhất ở nhóm béo phì ({best['fn_rate']*100:.1f}%) — mô hình bắt bệnh tốt hơn "
                    "ở người béo phì nhưng dễ bỏ sót hơn ở người có cân nặng bình thường. **Ý nghĩa lâm "
                    "sàng quan trọng:** bệnh tim mạch hoàn toàn có thể xảy ra ở người cân nặng bình "
                    "thường (do di truyền, hút thuốc, rối loạn lipid máu, tăng huyết áp không liên quan "
                    "béo phì — nhóm \"nguy cơ tim mạch ở người gầy\" được y văn ghi nhận là dễ bị bỏ "
                    "qua). Mô hình có thể đang dựa quá nhiều vào BMI như một yếu tố đại diện (proxy) "
                    "cho nguy cơ tổng thể — bác sĩ không nên loại trừ nguy cơ tim mạch chỉ vì bệnh "
                    "nhân có BMI bình thường."
                )
            else:
                notes.append(
                    f"**Theo BMI:** FN Rate chênh lệch đáng kể giữa các nhóm BMI (cao nhất ở "
                    f"{worst['bmi_group']}: {worst['fn_rate']*100:.1f}%, thấp nhất ở {best['bmi_group']}: "
                    f"{best['fn_rate']*100:.1f}%) — nên diễn giải kết quả thận trọng hơn ở nhóm BMI có "
                    "tỉ lệ bỏ sót cao hơn."
                )

    if not notes:
        notes.append(
            "Không phát hiện chênh lệch FN Rate đáng kể (>3 điểm %) giữa các nhóm tuổi/BMI — "
            "mô hình không có xu hướng bỏ sót tập trung vào một nhóm nhân khẩu học cụ thể nào."
        )
    return notes


def error_analysis(disease):
    df, _, _, extra_cols = load_oof_data(disease)
    y_prob, y_true, _ = official_oof_prob(disease)  # Nested Outer OOF — chính thức
    y_pred = (y_prob >= 0.5).astype(int)

    edf = df[extra_cols].copy()
    edf["y_true"] = y_true
    edf["y_pred"] = y_pred
    edf["correct"] = (edf["y_true"] == edf["y_pred"]).astype(int)
    edf["is_fn"] = ((edf["y_true"] == 1) & (edf["y_pred"] == 0)).astype(int)
    df = edf

    results = {"by_age_group": [], "by_bmi_group": []}

    if "shared_age" in df.columns:
        bins = [0, 40, 60, 200]
        labels = ["<40 tuổi", "40-60 tuổi", ">60 tuổi"]
        df["age_group"] = pd.cut(df["shared_age"], bins=bins, labels=labels)
        g = df.groupby("age_group", observed=True).agg(
            n=("correct", "size"), accuracy=("correct", "mean"),
            n_positive=("y_true", "sum"), fn_rate=("is_fn", "mean"),
        ).reset_index()
        results["by_age_group"] = json.loads(g.to_json(orient="records"))

    if "shared_bmi" in df.columns:
        bins = [0, 25, 30, 100]
        labels = ["BMI bình thường (<25)", "BMI thừa cân (25-30)", "BMI béo phì (>30)"]
        df["bmi_group"] = pd.cut(df["shared_bmi"], bins=bins, labels=labels)
        g = df.groupby("bmi_group", observed=True).agg(
            n=("correct", "size"), accuracy=("correct", "mean"),
            n_positive=("y_true", "sum"), fn_rate=("is_fn", "mean"),
        ).reset_index()
        results["by_bmi_group"] = json.loads(g.to_json(orient="records"))

    results["disease"] = disease
    results["source"] = "nested_cv_outer_oof"
    results["clinical_interpretation"] = _clinical_error_interpretation(
        disease, results["by_age_group"], results["by_bmi_group"]
    )
    return results


# ---------------------------------------------------------------------------
# 3. KIỂM ĐỊNH THỐNG KÊ — McNemar's Test (mô hình tốt nhất vs á quân)
# ---------------------------------------------------------------------------
def mcnemar_test(disease):
    """So sánh mô hình #1 (AUC OOF cao nhất) và #2. Nhờ đã lưu sẵn xác suất
    out-of-fold của CẢ 5 thuật toán (cùng cách chia fold) trong quá trình
    huấn luyện, KHÔNG cần huấn luyện lại ở đây nữa (khác bản trước)."""
    df, y_true, oof_probs, _ = load_oof_data(disease)
    best_name, second_name, _ = _best_second_names(disease)

    pred_best = (oof_probs[best_name] >= 0.5).astype(int)
    pred_second = (oof_probs[second_name] >= 0.5).astype(int)
    correct_best = (pred_best == y_true)
    correct_second = (pred_second == y_true)

    # Bảng 2x2: b = best đúng/second sai, c = best sai/second đúng
    b = int(np.sum(correct_best & ~correct_second))
    c = int(np.sum(~correct_best & correct_second))
    if b + c == 0:
        stat, p_value = 0.0, 1.0
    else:
        stat = (abs(b - c) - 1) ** 2 / (b + c)  # hiệu chỉnh liên tục (continuity correction)
        p_value = float(1 - chi2.cdf(stat, df=1))

    # Hiệu chỉnh đa kiểm định (Bonferroni): 4 phép McNemar được chạy (1/bệnh)
    # trong cùng một nghiên cứu -> ngưỡng ý nghĩa sau hiệu chỉnh = 0.05/4
    N_MCNEMAR_TESTS = 4
    bonferroni_alpha_mcnemar = 0.05 / N_MCNEMAR_TESTS

    return {
        "disease": disease,
        "comparison_basis": "legacy_full_data_oof",  # so sánh thuật toán A vs B, KHÔNG phải hiệu năng chính thức
        "is_official_performance": False,
        "evidence_level": "EXPLORATORY",
        "evidence_caveat": ("Cặp mô hình được chọn từ chính OOF dùng để kiểm định (selection bias) và các dự đoán OOF đến từ "
                            "các mô hình có tập huấn luyện chồng lấn (giả định độc lập bị vi phạm). Kết quả mang tính mô tả; "
                            "kiểm định xác nhận: reports/experiments/repeated_nested_cv (Nadeau-Bengio + Holm) hoặc locked test."),
        "best_model": best_name,
        "second_model": second_name,
        "b_best_correct_second_wrong": b,
        "c_best_wrong_second_correct": c,
        "mcnemar_statistic": float(stat),
        "p_value": p_value,
        "significant_0.05": bool(p_value < 0.05),
        "bonferroni_alpha": bonferroni_alpha_mcnemar,
        "significant_after_bonferroni": bool(p_value < bonferroni_alpha_mcnemar),
        "interpretation": (
            f"p<0.05 (chưa hiệu chỉnh) => {best_name} khác biệt có ý nghĩa thống kê so với {second_name}. "
            f"Sau hiệu chỉnh Bonferroni (ngưỡng={bonferroni_alpha_mcnemar:.4f} cho {N_MCNEMAR_TESTS} phép kiểm định): "
            + ("VẪN có ý nghĩa." if p_value < bonferroni_alpha_mcnemar else "KHÔNG còn ý nghĩa sau hiệu chỉnh.")
            if p_value < 0.05 else
            f"p>=0.05 => KHÔNG đủ bằng chứng để khẳng định {best_name} tốt hơn {second_name} "
            f"một cách có ý nghĩa thống kê, dù AUC nhích hơn."
        ),
    }


# ---------------------------------------------------------------------------
# 3b. DELONG TEST — so sánh trực tiếp 2 giá trị AUC (dựa trên TOÀN BỘ đường
#     cong ROC / xác suất dự đoán), khác với McNemar ở trên vốn chỉ so sánh
#     nhãn dự đoán tại 1 ngưỡng cố định (0.5). Đây là kiểm định chuẩn mực nhất
#     trong y văn để trả lời "AUC = 0.91 có thực sự khác AUC = 0.89 không?".
#     Cài đặt theo thuật toán DeLong nhanh (Sun & Xu, 2014, dựa trên midrank).
# ---------------------------------------------------------------------------
def _delong_compute_midrank(x):
    """Midrank: trung bình thứ hạng cho các giá trị trùng nhau."""
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N - 1 and Z[j] == Z[j + 1]:
            j += 1
        T[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _delong_auc_var_cov(preds_a, preds_b, y_true):
    """Trả về (AUC mỗi mô hình, ma trận hiệp phương sai 2x2) theo DeLong."""
    y_true = np.asarray(y_true)
    order = np.argsort(-y_true, kind="mergesort")
    preds = np.vstack([preds_a, preds_b])[:, order]
    y_sorted = y_true[order]
    m = int(np.sum(y_sorted == 1))  # số ca dương tính
    n = len(y_sorted) - m           # số ca âm tính
    k = preds.shape[0]

    tx = np.empty([k, m])
    ty = np.empty([k, n])
    tz = np.empty([k, m + n])
    for r in range(k):
        tx[r] = _delong_compute_midrank(preds[r, :m])
        ty[r] = _delong_compute_midrank(preds[r, m:])
        tz[r] = _delong_compute_midrank(preds[r])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1) / (2 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_test(disease):
    """Kiểm định DeLong giữa mô hình #1 (AUC OOF cao nhất) và #2, dùng thẳng
    xác suất out-of-fold đã lưu sẵn (không cần huấn luyện lại)."""
    df, y_true, oof_probs, _ = load_oof_data(disease)
    best_name, second_name, _ = _best_second_names(disease)

    prob_best = oof_probs[best_name]
    prob_second = oof_probs[second_name]

    aucs, cov = _delong_auc_var_cov(prob_best, prob_second, y_true)
    auc_diff = aucs[0] - aucs[1]
    var = max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 1e-12)
    z = auc_diff / np.sqrt(var)
    p_value = float(2 * (1 - norm.cdf(abs(z))))

    # Cùng logic hiệu chỉnh đa kiểm định như McNemar (4 bệnh => 4 phép DeLong)
    N_DELONG_TESTS = 4
    bonferroni_alpha_delong = 0.05 / N_DELONG_TESTS

    return {
        "disease": disease,
        "comparison_basis": "legacy_full_data_oof",  # so sánh thuật toán A vs B, KHÔNG phải hiệu năng chính thức
        "is_official_performance": False,
        "evidence_level": "EXPLORATORY",
        "evidence_caveat": ("Cặp mô hình được chọn từ chính OOF dùng để kiểm định (selection bias) và các dự đoán OOF đến từ "
                            "các mô hình có tập huấn luyện chồng lấn (giả định độc lập của DeLong bị vi phạm ⇒ p-value có thể "
                            "quá nhỏ). Kiểm định xác nhận: reports/experiments/repeated_nested_cv (Nadeau-Bengio + Holm) hoặc locked test."),
        "best_model": best_name, "second_model": second_name,
        "auc_best": float(aucs[0]), "auc_second": float(aucs[1]),
        "auc_difference": float(auc_diff),
        "z_statistic": float(z),
        "p_value": p_value,
        "significant_0.05": bool(p_value < 0.05),
        "bonferroni_alpha": bonferroni_alpha_delong,
        "significant_after_bonferroni": bool(p_value < bonferroni_alpha_delong),
        "interpretation": (
            f"DeLong z={z:.3f}, p={p_value:.4f}: chênh lệch AUC ({auc_diff:+.4f}) giữa "
            f"{best_name} và {second_name} " +
            ("CÓ ý nghĩa thống kê (dựa trên toàn bộ đường cong ROC, không chỉ 1 ngưỡng)."
             if p_value < 0.05 else
             "KHÔNG đủ ý nghĩa thống kê, dù điểm AUC nhích hơn — cần thận trọng khi kết luận "
             f"{best_name} 'tốt hơn' {second_name}.")
        ),
    }


# ---------------------------------------------------------------------------
# 3c. PRECISION-RECALL CURVE + AVERAGE PRECISION
#     Bổ sung cho ROC-AUC vì cả 4 bài toán đều mất cân bằng nhãn (tỷ lệ dương
#     tính < 50%) — ROC-AUC có thể "lạc quan giả" trong tình huống này, trong
#     khi PR Curve phản ánh đúng hơn hiệu năng trên lớp thiểu số (bệnh nhân
#     có nguy cơ).
# ---------------------------------------------------------------------------
def pr_curve_analysis(disease):
    y_prob, y_true, _ = official_oof_prob(disease)  # Nested Outer OOF — chính thức

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    ap = average_precision_score(y_true, y_prob)
    baseline = float(y_true.mean())  # AP kỳ vọng của một mô hình "đoán ngẫu nhiên"

    return {
        "disease": disease,
        "source": "nested_cv_outer_oof",
        "average_precision": float(ap),
        "baseline_positive_rate": baseline,
        "lift_over_baseline": float(ap / baseline) if baseline > 0 else None,
        "precision": [float(x) for x in precision],
        "recall": [float(x) for x in recall],
        "interpretation": (
            f"Average Precision = {ap:.4f} so với baseline (tỷ lệ dương tính) = {baseline:.4f} "
            f"=> gấp {(ap / baseline):.2f} lần một mô hình đoán ngẫu nhiên. Đây là bằng chứng "
            f"mô hình vẫn hữu ích thực sự trên lớp thiểu số, không chỉ nhờ ROC-AUC bị 'thổi phồng' "
            f"do mất cân bằng nhãn."
            if baseline > 0 else "Không đủ ca dương tính để tính baseline."
        ),
    }


# ---------------------------------------------------------------------------
# 3d. SHAP INTERACTION — mở rộng SHAP summary (từng đặc trưng riêng lẻ) sang
#     TƯƠNG TÁC giữa 2 đặc trưng (vd. BMI ảnh hưởng nguy cơ khác nhau tùy theo
#     Tuổi). Tính offline trên MẪU DỮ LIỆU (sample_size dòng, lấy từ dữ liệu
#     đã lưu trong quá trình huấn luyện) và lưu kết quả ra JSON, thay vì tính
#     trực tiếp trong dashboard — vì shap_interaction_values tốn nhiều thời
#     gian hơn hẳn so với SHAP values thông thường.
# ---------------------------------------------------------------------------
def shap_interaction_analysis(disease, sample_size=200, top_k=8):
    cfg = DISEASE_CONFIGS[disease]
    model = joblib.load(os.path.join(MODELS_DIR, f"{disease}_best_model.pkl"))
    preprocessor = joblib.load(os.path.join(MODELS_DIR, f"{disease}_preprocessor.pkl"))
    df, _, _, _ = load_oof_data(disease)
    X_raw = df[cfg["numeric_features"] + cfg["categorical_features"]]
    X_t = transform_to_df(preprocessor, X_raw)

    result = shap_interaction_summary(
        model, X_t.values, list(X_t.columns), max_display=top_k, sample_size=sample_size
    )
    if result is None:
        return {
            "disease": disease,
            "supported": False,
            "interpretation": (
                f"Mô hình tốt nhất của '{disease}' ({type(model).__name__}) chưa được thư viện SHAP "
                "hỗ trợ ổn định cho Interaction Values qua TreeExplainer (thường gặp với CatBoost) "
                "— bỏ qua phân tích tương tác cho bệnh này."
            ),
        }

    result["disease"] = disease
    result["supported"] = True
    top_pair = result["top_pairs"][0] if result["top_pairs"] else None
    result["interpretation"] = (
        f"Cặp đặc trưng tương tác mạnh nhất: {top_pair[0]} × {top_pair[1]} "
        f"(giá trị tương tác trung bình = {top_pair[2]:.4f}) — nghĩa là ảnh hưởng của "
        f"{top_pair[0]} lên nguy cơ dự đoán THAY ĐỔI tùy theo giá trị của {top_pair[1]}, "
        "chứ không đơn thuần cộng dồn độc lập như SHAP summary thông thường ngụ ý. "
        "SHAP explains model contribution, not causal effect — đây là tương tác mô "
        "hình HỌC ĐƯỢC từ dữ liệu, không phải bằng chứng quan hệ sinh lý/nhân quả thật."
        if top_pair else "Không tìm thấy cặp tương tác đáng kể."
    )
    return result


# ---------------------------------------------------------------------------
# 3e. STRATIFIED 5-FOLD CROSS-VALIDATION — hiển thị lại chi tiết từng fold đã
#     được tính SẴN trong quá trình huấn luyện chính (train_models.py), thay
#     vì chạy lại CV một lần nữa ở đây (tránh lãng phí tính toán trùng lặp:
#     đây CHÍNH LÀ phương pháp đánh giá chính thức của toàn bộ đề tài, không
#     còn là một phân tích "bổ sung" tách biệt như phiên bản trước).
# ---------------------------------------------------------------------------
def cross_validation_analysis(disease, n_splits=5):
    """CHÍNH THỨC: chi tiết từng OUTER fold của Nested CV (cv_data["outer_fold_results"],
    ghi bởi run_nested_model_selection) — đây là ước lượng unbiased của quy
    trình chọn mô hình. Phần "per_algorithm_reference" giữ lại chi tiết fold
    của riêng thuật toán được chọn theo full-data CV (LEGACY/NON-OFFICIAL,
    chỉ mang tính tham khảo/diễn giải, không phải số liệu chính thức)."""
    path = os.path.join(REPORTS_DIR, f"{disease}_cv_fold_details.json")
    with open(path, encoding="utf-8") as f:
        cv_data = json.load(f)

    outer_results = cv_data.get("outer_fold_results")
    if not outer_results:
        raise NestedCVArtifactError(
            f"'{disease}_cv_fold_details.json' không có outer_fold_results — "
            "chạy lại train_models.py/train_screening_models.py bằng pipeline "
            "nested CV hiện tại."
        )
    outer_df = pd.DataFrame(outer_results)
    nested_auc = cv_data["nested_metrics"]["Pooled Nested Outer ROC-AUC"]

    # Tham khảo (KHÔNG chính thức): fold detail của riêng thuật toán được
    # chọn theo full-data CV — hữu ích để xem 1 thuật toán cố định ổn định
    # ra sao, nhưng không phải ước lượng unbiased của TOÀN BỘ quy trình.
    best_name, _, metrics_df = _best_second_names(disease)
    per_algo_ref = None
    fmpath = os.path.join(REPORTS_DIR, f"{disease}_cv_fold_details.json")
    if best_name in cv_data.get("fold_metrics", {}):
        fold_df = pd.DataFrame(cv_data["fold_metrics"][best_name])
        per_algo_ref = {
            "algorithm": best_name,
            "mean_roc_auc": float(fold_df["roc_auc"].mean()),
            "std_roc_auc": float(fold_df["roc_auc"].std()),
            "note": "LEGACY/NON-OFFICIAL — full-data CV cho riêng 1 thuật toán cố định.",
        }

    return {
        "disease": disease,
        "source": "nested_cv_outer_oof",
        "outer_splits": cv_data.get("outer_splits", n_splits),
        "inner_splits": cv_data.get("inner_splits", 3),
        "outer_fold_results": outer_results,
        "selected_algorithm_per_outer_fold": [r["selected_model"] for r in outer_results],
        "mean_outer_roc_auc": float(outer_df["outer_auc"].mean()),
        "std_outer_roc_auc": float(outer_df["outer_auc"].std()),
        "nested_outer_roc_auc_pooled": float(nested_auc),
        "per_algorithm_reference": per_algo_ref,
        "interpretation": (
            f"Nested {cv_data.get('outer_splits', n_splits)}-Fold CV (outer, inner="
            f"{cv_data.get('inner_splits', 3)}): ROC-AUC = {outer_df['outer_auc'].mean():.4f} ± "
            f"{outer_df['outer_auc'].std():.4f} giữa các outer fold (AUC gộp Nested Outer OOF trên "
            f"toàn bộ dữ liệu = {nested_auc:.4f} — đây là con số CHÍNH THỨC, ước lượng unbiased của "
            "CẢ quy trình chọn mô hình, không chỉ của 1 thuật toán cố định). Độ lệch chuẩn giữa các "
            "outer fold "
            + (f"nhỏ (±{outer_df['outer_auc'].std():.4f}) cho thấy kết quả ỔN ĐỊNH."
               if outer_df["outer_auc"].std() < 0.05 else
               f"khá lớn (±{outer_df['outer_auc'].std():.4f}) — cần thận trọng khi khái quát hóa.")
        ),
    }


# ---------------------------------------------------------------------------
# 4. INCREMENTAL/STAGED ABLATION — đóng góp của từng thành phần pipeline.
#    Gọi là "Ablation Study" trong các phiên bản trước, nhưng tên gọi đó dễ
#    gây hiểu lầm là ablation kinh điển (bỏ TỪNG đặc trưng một, xem tác động
#    riêng lẻ). Ở đây các thành phần được CỘNG DẦN theo từng GIAI ĐOẠN (Stage
#    1 → Stage 2 → Stage 3, xem ablation_study() bên dưới) — tên gọi chính
#    xác hơn là "Incremental/Staged Ablation" (đôi khi gọi "cumulative/staged
#    feature ablation" trong tài liệu).
# ---------------------------------------------------------------------------
def _select_baseline_numeric_features(cfg, k=3):
    """Chọn k đặc trưng số làm Baseline (Stage 1) cho Incremental/Staged Ablation.

    SỬA LỖI đã phát hiện qua code review: trước đây lấy đơn giản
    `numeric_features[:3]`, vô tình chọn phải đặc trưng cần xét nghiệm máu
    (vd. HbA1c_level ở Diabetes, TotChol ở Hypertension-NHANES) — mâu thuẫn
    với thông điệp "sàng lọc không cần xét nghiệm" ở Chương 7. Nay ưu tiên
    đặc trưng KHÔNG cần xét nghiệm trước; chỉ dùng đến lab_features nếu
    không đủ k đặc trưng phi xét nghiệm (không xảy ra ở 4 bệnh hiện tại)."""
    lab = set(cfg.get("lab_features", []))
    non_lab = [f for f in cfg["numeric_features"] if f not in lab]
    if len(non_lab) >= k:
        return non_lab[:k]
    # Dự phòng: không đủ đặc trưng phi xét nghiệm -> bổ sung thêm từ lab_features
    remaining = [f for f in cfg["numeric_features"] if f not in non_lab]
    return (non_lab + remaining)[:k]


def _build_baseline_preprocessor(core_numeric):
    """Preprocessor tối giản (chỉ Impute + Scale) dùng riêng cho Stage 1 của
    Incremental/Staged Ablation — không one-hot, không dùng đặc trưng phân loại."""
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), core_numeric),
    ])


def ablation_study(disease, n_splits=5):
    """Incremental/Staged Ablation bằng Stratified 5-Fold CV (Out-Of-Fold) cho
    MỖI giai đoạn — thay cho 1 lần chia 80/20 duy nhất của phiên bản trước.
    Stage 3 (thuật toán tốt nhất + đầy đủ đặc trưng) chính là con số OOF đã
    tính sẵn trong quá trình huấn luyện chính thức (metrics_comparison.csv),
    không cần chạy lại."""
    cfg = DISEASE_CONFIGS[disease]
    raw = load_raw(disease)
    df_full = clean(disease, raw)
    X = get_feature_frame(disease, df_full)
    y_arr = get_label(disease, df_full).values
    core_numeric = _select_baseline_numeric_features(cfg)

    stages = []

    # Stage 1: Baseline — vài đặc trưng số cốt lõi + Logistic Regression
    oof1, _, _ = run_multimodel_oof(
        X[core_numeric], y_arr,
        build_preprocessor_fn=lambda: _build_baseline_preprocessor(core_numeric),
        make_model_fn=lambda name: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        model_names=["Baseline_LR"], n_splits=n_splits,
    )
    auc1 = float(roc_auc_score(y_arr, oof1["Baseline_LR"]))
    stages.append({"stage": f"Baseline: {len(core_numeric)} đặc trưng số + Logistic Regression (5-Fold OOF)", "roc_auc": auc1})

    # Stage 2: + Toàn bộ đặc trưng (one-hot đầy đủ) vẫn Logistic Regression
    oof2, _, _ = run_multimodel_oof(
        X, y_arr, build_preprocessor_fn=lambda: build_preprocessor(disease),
        make_model_fn=lambda name: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
        model_names=["FullFeat_LR"], n_splits=n_splits,
    )
    auc2 = float(roc_auc_score(y_arr, oof2["FullFeat_LR"]))
    stages.append({"stage": "+ Toàn bộ đặc trưng (one-hot đầy đủ) + Logistic Regression (5-Fold OOF)", "roc_auc": auc2})

    # Stage 3: + Thuật toán tốt nhất — TÁI SỬ DỤNG con số Nested Outer OOF
    # CHÍNH THỨC đã có sẵn (best_model_metadata.json["official_performance"]),
    # tránh tính toán trùng lặp VÀ tránh dùng nhầm số legacy (full-data CV,
    # không nested) như phiên bản trước.
    best_name, _, metrics_df = _best_second_names(disease)
    with open(os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    auc3 = official_nested_metrics(meta)["roc_auc"]
    stages.append({"stage": f"+ Thuật toán {best_name} = Full Model chính thức (Nested Outer OOF, xem best_model_metadata.json)", "roc_auc": auc3})

    return {"disease": disease, "stages": stages}


# ---------------------------------------------------------------------------
# 2b. ABLATION STUDY ĐA SEED — lặp lại 3 giai đoạn (Baseline / +Full Features /
#     +Best Algorithm) qua nhiều seed khác nhau, báo cáo mean ± std thay vì 1
#     lần chạy đơn lẻ, để trả lời câu hỏi "kết quả có ổn định không hay do may
#     rủi ở 1 lần chia tập cụ thể".
# ---------------------------------------------------------------------------
def ablation_study_multiseed(disease, seeds=(42, 1, 7, 123, 2024), n_splits=5):
    """Lặp lại Ablation Study qua nhiều seed KHÁC NHAU của Stratified 5-Fold
    CV (Repeated K-Fold) — mỗi seed reshuffle lại cách chia fold hoàn toàn,
    báo cáo mean ± std giữa các seed. Nghiêm ngặt hơn hẳn việc lặp lại nhiều
    seed của 1 lần chia 80/20 (phiên bản trước), vì mỗi seed ở đây tự nó đã
    là một đánh giá Out-Of-Fold trên 100% dữ liệu."""
    cfg = DISEASE_CONFIGS[disease]
    raw = load_raw(disease)
    df_full = clean(disease, raw)
    X = get_feature_frame(disease, df_full)
    y_arr = get_label(disease, df_full).values
    core_numeric = _select_baseline_numeric_features(cfg)

    best_name, _, _ = _best_second_names(disease)

    label_baseline = f"Baseline ({len(core_numeric)} đặc trưng số + LogReg)"
    label_full_lr = "+ Toàn bộ đặc trưng (one-hot) + LogReg"
    label_best = f"+ Thuật toán {best_name}"
    stage_aucs = {label_baseline: [], label_full_lr: [], label_best: []}

    for seed in seeds:
        oof1, _, _ = run_multimodel_oof(
            X[core_numeric], y_arr,
            build_preprocessor_fn=lambda: _build_baseline_preprocessor(core_numeric),
            make_model_fn=lambda name: LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            model_names=["Baseline_LR"], n_splits=n_splits, random_state=seed,
        )
        stage_aucs[label_baseline].append(float(roc_auc_score(y_arr, oof1["Baseline_LR"])))

        oof23, _, _ = run_multimodel_oof(
            X, y_arr, build_preprocessor_fn=lambda: build_preprocessor(disease),
            make_model_fn=lambda name: (
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
                if name == "FullFeat_LR" else make_model(best_name)
            ),
            model_names=["FullFeat_LR", "BestAlgo"], n_splits=n_splits, random_state=seed,
        )
        stage_aucs[label_full_lr].append(float(roc_auc_score(y_arr, oof23["FullFeat_LR"])))
        stage_aucs[label_best].append(float(roc_auc_score(y_arr, oof23["BestAlgo"])))

    summary = []
    for stage, aucs in stage_aucs.items():
        arr = np.array(aucs)
        summary.append({
            "stage": stage, "mean_auc": float(arr.mean()), "std_auc": float(arr.std()),
            "min_auc": float(arr.min()), "max_auc": float(arr.max()), "all_aucs": [float(a) for a in arr],
        })

    return {
        "disease": disease, "n_seeds": len(seeds), "seeds": list(seeds), "n_splits": n_splits,
        "stages": summary,
        "note": (
            "Mỗi seed = 1 lần chạy lại toàn bộ Stratified 5-Fold CV với cách chia fold khác nhau "
            "(Repeated K-Fold Cross-Validation), nghiêm ngặt hơn việc lặp lại nhiều seed của 1 lần "
            "chia 80/20 duy nhất."
        ),
    }


# ---------------------------------------------------------------------------
# 3b. FAIRNESS ANALYSIS — hiệu năng mô hình có công bằng giữa các nhóm bệnh
#     nhân (giới tính, độ tuổi) không? Dùng 2 chỉ số kinh điển trong tài liệu
#     Fairness ML: Demographic Parity Difference và Equal Opportunity
#     Difference (chênh lệch Recall/TPR giữa các nhóm).
# ---------------------------------------------------------------------------
def fairness_analysis(disease):
    cfg = DISEASE_CONFIGS[disease]
    full_df, _, _, extra_cols = load_oof_data(disease)
    y_prob, y_true, _ = official_oof_prob(disease)  # Nested Outer OOF — chính thức
    y_pred = (y_prob >= 0.5).astype(int)

    df = full_df[extra_cols].copy()
    df["y_true"] = y_true
    df["y_pred"] = y_pred

    def group_metrics(sub):
        tp = ((sub["y_true"] == 1) & (sub["y_pred"] == 1)).sum()
        fn = ((sub["y_true"] == 1) & (sub["y_pred"] == 0)).sum()
        fp = ((sub["y_true"] == 0) & (sub["y_pred"] == 1)).sum()
        tn = ((sub["y_true"] == 0) & (sub["y_pred"] == 0)).sum()
        n = len(sub)
        tpr = tp / (tp + fn) if (tp + fn) > 0 else float("nan")  # Recall/Sensitivity
        fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
        selection_rate = (tp + fp) / n if n > 0 else float("nan")  # % được dự đoán dương tính
        accuracy = (tp + tn) / n if n > 0 else float("nan")
        return {"n": int(n), "accuracy": accuracy, "tpr_recall": tpr, "fpr": fpr, "selection_rate": selection_rate}

    result = {"disease": disease, "by_gender": [], "by_age_group": []}

    gender_col = cfg.get("gender_col")
    gender_map = cfg.get("gender_map", {})
    if gender_col and gender_col in df.columns:
        df["_gender_std"] = df[gender_col].map(gender_map).fillna(df[gender_col].astype(str))
        rows = []
        for g, sub in df.groupby("_gender_std"):
            m = group_metrics(sub)
            m["group"] = g
            rows.append(m)
        result["by_gender"] = rows
        if len(rows) >= 2:
            tprs = [r["tpr_recall"] for r in rows if not np.isnan(r["tpr_recall"])]
            sels = [r["selection_rate"] for r in rows if not np.isnan(r["selection_rate"])]
            result["equal_opportunity_diff"] = float(max(tprs) - min(tprs)) if len(tprs) >= 2 else None
            result["demographic_parity_diff"] = float(max(sels) - min(sels)) if len(sels) >= 2 else None

    if "shared_age" in df.columns:
        bins = [0, 40, 60, 200]
        labels = ["<40 tuổi", "40-60 tuổi", ">60 tuổi"]
        df["_age_group"] = pd.cut(df["shared_age"], bins=bins, labels=labels)
        rows = []
        for g, sub in df.groupby("_age_group", observed=True):
            m = group_metrics(sub)
            m["group"] = str(g)
            rows.append(m)
        result["by_age_group"] = rows
        tprs = [r["tpr_recall"] for r in rows if not np.isnan(r["tpr_recall"])]
        result["equal_opportunity_diff_age"] = float(max(tprs) - min(tprs)) if len(tprs) >= 2 else None

    th = 0.1  # ngưỡng tham khảo phổ biến trong tài liệu Fairness ML (vd. thư viện Fairlearn)
    eod = result.get("equal_opportunity_diff")
    result["fairness_flag"] = (
        "⚠️ Chênh lệch Recall giữa các nhóm giới tính > 0.10 — cần xem xét thêm"
        if (eod is not None and eod > th) else
        "✅ Chênh lệch Recall giữa các nhóm giới tính trong ngưỡng chấp nhận được (≤0.10)"
    )
    result["source"] = "nested_cv_outer_oof"
    result["interpretation"] = (
        "Equal Opportunity Difference đo chênh lệch Recall/Sensitivity (tỉ lệ phát hiện đúng ca "
        "dương tính) giữa các nhóm — quan trọng hơn Accuracy trong bối cảnh y tế vì Recall thấp ở "
        "một nhóm nghĩa là nhóm đó dễ bị bỏ sót bệnh hơn. Demographic Parity Difference đo chênh "
        "lệch tỉ lệ được dự đoán dương tính. Ngưỡng 0.10 tham khảo theo thông lệ phổ biến của các "
        "thư viện Fairness ML (vd. Fairlearn), không phải chuẩn pháp lý bắt buộc."
    )
    return result


# ---------------------------------------------------------------------------
# 3d. FAIRNESS MITIGATION — FPR DISPARITY REDUCTION (hiệu chỉnh ngưỡng quyết
#     định riêng theo nhóm, post-processing, không cần huấn luyện lại mô
#     hình). Kỹ thuật tương tự ThresholdOptimizer của Fairlearn NHƯNG chỉ tìm
#     ngưỡng riêng cho từng nhóm sao cho False Positive Rate (FPR) giữa các
#     nhóm gần bằng nhau.
#
# TÊN GỌI (quan trọng, tránh gọi sai thuật ngữ): kỹ thuật này KHÔNG được gọi
# là "Equalized Odds" — Equalized Odds (Hardt et al., 2016) yêu cầu tối ưu
# ĐỒNG THỜI cả True Positive Rate (TPR) VÀ False Positive Rate (FPR) giữa các
# nhóm. Ở đây chỉ tối ưu FPR (đúng hơn là một dạng gần với Predictive
# Equality — cân bằng FPR); TPR chỉ được BÁO CÁO (tpr_gap) để theo dõi, KHÔNG
# được đưa vào mục tiêu tối ưu. Vì vậy tên gọi chính xác là "FPR disparity
# reduction". Nếu sau này mở rộng để tối ưu đồng thời cả TPR và FPR thì mới
# nên gọi là Equalized Odds.
#
# LƯU Ý QUAN TRỌNG (giới hạn cần nêu rõ khi trình bày): ngưỡng được TÌM và
# ĐÁNH GIÁ trên CÙNG một tập dữ liệu (toàn bộ N dòng, xác suất Out-Of-Fold)
# — đây là minh chứng khái niệm (proof of concept), không phải quy trình
# chuẩn cho triển khai thực tế (lẽ ra ngưỡng phải được hiệu chỉnh trên tập
# validation ĐỘC LẬP với tập dùng để báo cáo kết quả cuối cùng, để tránh lạc
# quan hoá). Chuyển sang dùng Out-Of-Fold (toàn bộ dữ liệu, thay vì chỉ 20%
# tập test giữ lại như phiên bản trước) đã làm giảm đáng kể rủi ro "cỡ mẫu
# nhỏ" so với trước, nhưng KHÔNG loại bỏ hoàn toàn hạn chế nêu trên.
# ---------------------------------------------------------------------------
def fairness_mitigation_group_threshold(disease, group_col=None, n_splits=5, random_state=RANDOM_STATE):
    """FPR disparity reduction: hiệu chỉnh ngưỡng quyết định riêng theo nhóm
    để giảm chênh lệch False Positive Rate (KHÔNG phải Equalized Odds — chỉ
    tối ưu FPR, không tối ưu đồng thời TPR; xem comment đầu hàm), đánh giá
    bằng NESTED STRATIFIED K-FOLD thay vì fit và đánh giá trên CÙNG một tập
    dữ liệu Out-Of-Fold (hạn chế của phiên bản trước). Ở MỖI fold: ngưỡng tối
    ưu cho từng nhóm được tìm CHỈ trên phần "fit" (dùng ROC curve của fold
    đó), rồi được ĐÁNH GIÁ trên phần "eval" — hoàn toàn KHÔNG được dùng để
    xác định ngưỡng. Lặp lại 5 lần (mỗi dòng dữ liệu đều có đúng 1 lần được
    dùng làm "eval"), báo cáo mean ± std giữa các fold — vừa tránh lạc quan
    hoá (không dùng cùng dữ liệu 2 lần), vừa cho biết độ ổn định của hiệu quả
    mitigation."""
    from sklearn.metrics import roc_curve
    from sklearn.model_selection import StratifiedKFold

    cfg = DISEASE_CONFIGS[disease]
    group_col = group_col or cfg.get("gender_col")
    if not group_col:
        return None

    full_df, _, _, _ = load_oof_data(disease)
    y_prob, y_true, _ = official_oof_prob(disease)  # Nested Outer OOF — chính thức
    gender_map = cfg.get("gender_map", {})
    groups = full_df[group_col].map(gender_map).fillna(full_df[group_col].astype(str)).values
    unique_groups = sorted(set(groups))

    def metrics_at_threshold(yt, yp_prob, thresh):
        yp = (yp_prob >= thresh).astype(int)
        tp = int(((yt == 1) & (yp == 1)).sum()); fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum()); tn = int(((yt == 0) & (yp == 0)).sum())
        return {
            "tpr_recall": tp / (tp + fn) if (tp + fn) > 0 else float("nan"),
            "fpr": fp / (fp + tn) if (fp + tn) > 0 else float("nan"),
            "selection_rate": (tp + fp) / len(yt) if len(yt) > 0 else float("nan"),
        }

    def gap(d, key):
        vals = [d[g][key] for g in d if not np.isnan(d[g][key])]
        return float(max(vals) - min(vals)) if len(vals) >= 2 else None

    # Stratify theo (nhãn, nhóm) kết hợp để mỗi fold đều có đủ đại diện của
    # cả 2 nhóm giới tính lẫn cả 2 lớp nhãn.
    strat_key = np.array([f"{g}_{y}" for g, y in zip(groups, y_true)])
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    fold_before, fold_after, fold_thresholds = [], [], []
    for fit_idx, eval_idx in skf.split(np.zeros(len(y_true)), strat_key):
        fit_neg_mask = y_true[fit_idx] == 0
        overall_fpr_at_default = float(
            ((y_prob[fit_idx] >= 0.5) & fit_neg_mask).sum() / max(1, fit_neg_mask.sum())
        )

        before_g, after_g, thresh_g = {}, {}, {}
        for g in unique_groups:
            fit_mask = groups[fit_idx] == g
            eval_mask = groups[eval_idx] == g
            if fit_mask.sum() < 10 or eval_mask.sum() < 5:
                continue  # nhóm quá nhỏ trong fold này để ước lượng đáng tin cậy

            # "Trước" (ngưỡng mặc định 0,5): đánh giá trên fold EVAL
            before_g[g] = metrics_at_threshold(y_true[eval_idx][eval_mask], y_prob[eval_idx][eval_mask], 0.5)

            # Tìm ngưỡng tối ưu CHỈ trên fold FIT (chưa từng thấy fold eval)
            fpr_curve, _, thresh_curve = roc_curve(y_true[fit_idx][fit_mask], y_prob[fit_idx][fit_mask])
            best_idx = int(np.argmin(np.abs(fpr_curve - overall_fpr_at_default)))
            g_thresh = float(thresh_curve[best_idx])
            thresh_g[g] = g_thresh

            # "Sau": đánh giá ngưỡng đó trên fold EVAL (độc lập với fold dùng để xác định ngưỡng)
            after_g[g] = metrics_at_threshold(y_true[eval_idx][eval_mask], y_prob[eval_idx][eval_mask], g_thresh)

        if len(before_g) < 2:
            continue
        fold_before.append({"fpr_gap": gap(before_g, "fpr"), "selection_rate_gap": gap(before_g, "selection_rate"), "tpr_gap": gap(before_g, "tpr_recall")})
        fold_after.append({"fpr_gap": gap(after_g, "fpr"), "selection_rate_gap": gap(after_g, "selection_rate"), "tpr_gap": gap(after_g, "tpr_recall")})
        fold_thresholds.append(thresh_g)

    def agg(fold_list, key):
        vals = [f[key] for f in fold_list if f[key] is not None]
        return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)

    before_summary = {f"{m}_mean": agg(fold_before, f"{m}_gap")[0] for m in ("fpr", "selection_rate", "tpr")}
    before_summary.update({f"{m}_std": agg(fold_before, f"{m}_gap")[1] for m in ("fpr", "selection_rate", "tpr")})
    after_summary = {f"{m}_mean": agg(fold_after, f"{m}_gap")[0] for m in ("fpr", "selection_rate", "tpr")}
    after_summary.update({f"{m}_std": agg(fold_after, f"{m}_gap")[1] for m in ("fpr", "selection_rate", "tpr")})

    # Ngưỡng triển khai cuối cùng: trung bình qua các fold (ổn định hơn 1 fold đơn lẻ,
    # và không "rò rỉ" vì mỗi fold-threshold vốn đã chỉ dùng dữ liệu fit của fold đó)
    final_thresholds = {
        g: float(np.mean([f[g] for f in fold_thresholds if g in f]))
        for g in unique_groups if any(g in f for f in fold_thresholds)
    }

    return {
        "disease": disease, "group_col": group_col, "groups": unique_groups,
        "source": "nested_cv_outer_oof",
        "n_splits": n_splits, "n_folds_used": len(fold_before),
        "per_group_thresholds": final_thresholds,
        "method": "fpr_disparity_reduction",  # KHÔNG phải Equalized Odds — chỉ tối ưu FPR, xem comment đầu hàm
        "before": {
            "fpr_gap": before_summary["fpr_mean"], "fpr_gap_std": before_summary["fpr_std"],
            "selection_rate_gap": before_summary["selection_rate_mean"], "selection_rate_gap_std": before_summary["selection_rate_std"],
            "tpr_gap": before_summary["tpr_mean"], "tpr_gap_std": before_summary["tpr_std"],
        },
        "after": {
            "fpr_gap": after_summary["fpr_mean"], "fpr_gap_std": after_summary["fpr_std"],
            "selection_rate_gap": after_summary["selection_rate_mean"], "selection_rate_gap_std": after_summary["selection_rate_std"],
            "tpr_gap": after_summary["tpr_mean"], "tpr_gap_std": after_summary["tpr_std"],
        },
        "caveat": (
            f"Ngưỡng được tìm và đánh giá bằng Nested Stratified {n_splits}-Fold: mỗi fold, ngưỡng "
            "tối ưu chỉ được xác định trên phần 'fit', rồi đánh giá trên phần 'eval' ĐỘC LẬP (chưa "
            "từng dùng để xác định ngưỡng) — khác phiên bản trước (dùng chung 1 tập Out-Of-Fold cho "
            "cả 2 việc). Mean ± std giữa các fold phản ánh cả hiệu quả VÀ độ ổn định của việc mitigation. "
            "Fairness mitigation parameters are selected without access to the outer validation fold "
            "used to report the 'after' numbers. Xác suất nền (y_prob) dùng ở đây là Nested Outer OOF "
            "chính thức (không phải legacy full-data OOF)."
        ),
    }


# ---------------------------------------------------------------------------
# 3c. ROBUSTNESS ANALYSIS — hiệu năng mô hình có ổn định khi dữ liệu đầu vào
#     bị nhiễu / trôi nhẹ không (mô phỏng sai số đo lường hoặc thay đổi nhỏ
#     trong phân phối dữ liệu thực tế)?
#
#     LƯU Ý PHƯƠNG PHÁP (quan trọng): mô hình dùng ở đây là mô hình TRIỂN KHAI
#     CUỐI (đã huấn luyện lại trên 100% dữ liệu, xem cv_utils.py), nên việc dự
#     đoán ở mức nhiễu 0% trên CHÍNH dữ liệu đã huấn luyện nó không phải một
#     phép đánh giá độc lập/out-of-fold — con số AUC tuyệt đối ở mức 0% nhiễu
#     vì vậy có thể lạc quan hơn thực tế. KHÔNG dùng con số này làm điểm tham
#     chiếu "hiệu năng thật" của mô hình; ĐIỂM THAM CHIẾU ĐỘC LẬP đáng tin cậy
#     là AUC Out-Of-Fold đã tính sẵn ở nơi khác (oof_auc_reference bên dưới —
#     ước lượng gần nhất với hiệu năng trên dữ liệu mới mà không cần tách
#     riêng dữ liệu). Vì vậy phần đáng đọc và trích dẫn của phân tích này là
#     ĐỘ SỤT GIẢM TƯƠNG ĐỐI theo nhiễu (ΔAUC = AUC(0% nhiễu, in-sample) -
#     AUC(mức nhiễu x)), KHÔNG phải giá trị AUC tuyệt đối ở từng cột.
# ---------------------------------------------------------------------------
def robustness_analysis(disease, noise_levels=(0.0, 0.05, 0.10, 0.20, 0.30)):
    cfg = DISEASE_CONFIGS[disease]
    model = joblib.load(os.path.join(MODELS_DIR, f"{disease}_best_model.pkl"))
    preprocessor = joblib.load(os.path.join(MODELS_DIR, f"{disease}_preprocessor.pkl"))
    full_df, y_true, _, _ = load_oof_data(disease)
    with open(os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json"), encoding="utf-8") as f:
        _meta_for_ref = json.load(f)
    oof_auc = official_nested_metrics(_meta_for_ref)["roc_auc"]  # điểm tham chiếu CHÍNH THỨC (Nested Outer OOF)

    X_raw = full_df[cfg["numeric_features"] + cfg["categorical_features"]]
    X_t = transform_to_df(preprocessor, X_raw)
    rng = np.random.RandomState(RANDOM_STATE)
    col_std = X_t.std(axis=0).replace(0, 1.0)

    results = []
    baseline_auc = None
    for nl in noise_levels:
        if nl == 0.0:
            X_noisy = X_t
        else:
            noise = rng.normal(0.0, nl, size=X_t.shape) * col_std.values
            X_noisy = X_t + noise
        y_prob = model.predict_proba(X_noisy)[:, 1]
        auc = roc_auc_score(y_true, y_prob)
        if nl == 0.0:
            baseline_auc = auc
        results.append({
            "noise_level_pct": round(nl * 100, 1),
            "roc_auc": float(auc),
            # ΔAUC so với baseline in-sample (0% nhiễu) — chỉ số ƯU TIÊN đọc,
            # đo độ NHẠY CẢM với nhiễu chứ không khẳng định AUC tuyệt đối
            "delta_auc_from_baseline": float(baseline_auc - auc),
            # ΔAUC so với điểm tham chiếu ĐỘC LẬP/OOF — cách nhìn thận trọng
            # hơn, tính cả khoảng lạc quan (nếu có) giữa in-sample và OOF
            "delta_auc_from_oof_reference": float(oof_auc - auc),
        })
        # Giữ tên trường cũ để tương thích ngược (Dashboard/reports hiện có)
        results[-1]["auc_drop_from_baseline"] = results[-1]["delta_auc_from_baseline"]

    max_drop = max(r["delta_auc_from_baseline"] for r in results)
    return {
        "disease": disease,
        "baseline_auc": float(baseline_auc),
        "oof_auc_reference": oof_auc,
        "noise_robustness": results,
        "max_auc_drop": float(max_drop),
        "max_delta_auc": float(max_drop),
        "noise_type": "gaussian_perturbation_only",
        "robustness_flag": (
            "✅ Ổn định trước nhiễu Gauss — ΔAUC dưới 0.05 ngay cả ở mức nhiễu 30% độ lệch chuẩn "
            "(KHÔNG suy rộng thành 'ổn định trước mọi kiểu distribution shift')"
            if max_drop < 0.05 else
            "⚠️ Nhạy cảm với nhiễu Gauss — ΔAUC giảm hơn 0.05 khi dữ liệu bị nhiễu, cần thận trọng khi triển khai thực tế"
        ),
        "interpretation": (
            "Mô phỏng nhiễu Gauss (tỉ lệ theo độ lệch chuẩn từng đặc trưng), đại diện cho sai số đo "
            "lường hoặc trôi dữ liệu nhẹ trong thực tế (vd. thiết bị đo huyết áp/đường huyết có sai "
            "số, người dùng nhập liệu không chính xác tuyệt đối). Đây là kiểm tra Robustness sơ bộ "
            "(perturbation test), KHÔNG thay thế cho việc giám sát Data Drift thật trên dữ liệu "
            "production theo thời gian (đã nêu ở hướng phát triển). LƯU Ý PHƯƠNG PHÁP: mức 0% nhiễu "
            f"ở đây dùng mô hình triển khai cuối (đã huấn luyện trên 100% dữ liệu) dự đoán lại trên "
            f"chính dữ liệu đó nên có thể lạc quan hơn một chút so với AUC Out-Of-Fold ĐỘC LẬP/chính "
            f"thức ({oof_auc:.4f}) — phần đáng tin cậy nhất để đọc ở bảng này là ΔAUC (độ sụt giảm "
            "tương đối) khi tăng nhiễu, KHÔNG phải giá trị AUC tuyệt đối ở cột đầu tiên. Khi có thể, "
            "nên ưu tiên đối chiếu ΔAUC so với điểm tham chiếu OOF (delta_auc_from_oof_reference) "
            "thay vì so với baseline in-sample, vì đây là phép so sánh thận trọng hơn."
        ),
    }


#-----------------------------------------------------------------------------
# 5. SO SÁNH VỚI NGHIÊN CỨU ĐÃ CÔNG BỐ (Benchmark Comparison)
#    Số liệu lấy từ các bài báo dùng ĐÚNG hoặc cùng họ bộ dữ liệu Kaggle.
# ---------------------------------------------------------------------------
BENCHMARK_TABLE = {
    "diabetes": {
        "own_auc": None,  # điền tự động từ metadata
        "own_model": None,
        "references": [
            {"nguon": "Healthcare, 13(20):2588 (2025) — SMOTE+SHAP, cùng bộ Diabetes Prediction Dataset (100.000 dòng, Kaggle)",
             "model": "Random Forest", "auc": 0.998, "note": "Accuracy 96,9%; đánh giá trên mẫu con 1.500 bản ghi, CV 5-fold"},
            {"nguon": "PLOS ONE 10.1371/journal.pone.0311222 (2024) — bộ BRFSS Kaggle (khác bộ dữ liệu, cùng bài toán)",
             "model": "XGBoost", "auc": 0.828, "note": "Dữ liệu mất cân bằng nặng hơn (tỉ lệ 6:1)"},
        ],
    },
    "cardio": {
        "own_auc": None,
        "own_model": None,
        "references": [
            {"nguon": "PMC10036320 (2023) — đúng bộ Cardiovascular Disease Dataset (70.000 dòng, Kaggle, sulianova)",
             "model": "XGBH (XGBoost cải tiến)", "auc": 0.81, "note": "Baseline risk score chỉ đạt AUC 0.65"},
            {"nguon": "PMC10036320 (2023) — cùng bộ dữ liệu",
             "model": "Baseline risk score (không dùng ML)", "auc": 0.65, "note": "Mốc so sánh tối thiểu"},
        ],
    },
    "hypertension": {
        "own_auc": None,
        "own_model": None,
        "references": [
            {"nguon": "PLOS ONE 10.1371/journal.pone.0240370 — Qatar Biobank (dữ liệu THẬT, không phải Kaggle tổng hợp)",
             "model": "Logistic Regression", "auc": 0.87, "note": "Dữ liệu lâm sàng thật, có tín hiệu dự đoán rõ"},
            {"nguon": "PMC10510409 — NHANES 2017-2020 (dữ liệu THẬT)",
             "model": "Fusion model", "auc": 0.966, "note": "Dữ liệu lâm sàng thật với xét nghiệm máu đầy đủ"},
            {"nguon": "PMC5905952 — Henry Ford FIT Project (dữ liệu THẬT)",
             "model": "Random Tree Forest", "auc": 0.93, "note": "Dữ liệu đo gắng sức tim mạch thật"},
        ],
        "note_dac_biet": (
            "Ba nghiên cứu đối chứng đều dùng DỮ LIỆU LÂM SÀNG THẬT và đạt AUC 0.87-0.966, "
            "chứng minh tăng huyết áp VỐN DĨ có thể dự đoán được từ yếu tố nguy cơ khi dữ liệu "
            "phản ánh đúng sinh lý. Điều này càng củng cố kết luận rằng AUC ≈ 0.50 trên bộ dữ liệu "
            "Kaggle tổng hợp mà đề tài này sử dụng là vấn đề CHẤT LƯỢNG DỮ LIỆU, không phải do "
            "hypertension là bài toán không thể dự đoán được. Xem đối chứng trực tiếp bằng NHANES "
            "thật ở mục 'hypertension_nhanes' bên dưới."
        ),
    },
    "hypertension_nhanes": {
        "own_auc": None,
        "own_model": None,
        "references": [
            {"nguon": "PLOS ONE 10.1371/journal.pone.0240370 — Qatar Biobank (dữ liệu NHANES-derived)",
             "model": "Logistic Regression", "auc": 0.87, "note": "Dự đoán từ yếu tố nguy cơ, không dùng huyết áp làm đầu vào"},
            {"nguon": "PMC10510409 — NHANES 2017-2020 (dữ liệu NHANES-derived, chu kỳ khác)",
             "model": "Fusion model", "auc": 0.966, "note": "Có thêm xét nghiệm máu đầy đủ"},
        ],
        "note_dac_biet": (
            "Đây là bộ dữ liệu ĐỐI CHỨNG TRỰC TIẾP cho bộ Hypertension Kaggle tổng hợp ở trên: "
            "cùng bài toán (dự đoán tăng huyết áp), cùng kiến trúc pipeline, cùng bộ 5 mô hình, "
            "nhưng dùng dữ liệu NHANES-derived (CDC) thay vì dữ liệu tổng hợp. Nếu Label Validity Check "
            "báo Pass và AUC cải thiện rõ rệt so với bộ Kaggle (AUC≈0.50), đây là bằng chứng thực "
            "nghiệm trực tiếp rằng vấn đề nằm ở chất lượng dữ liệu, không phải ở phương pháp."
        ),
    },
}


def _find_contiguous_useful_segments(thresholds, useful_mask):
    """Tìm các ĐOẠN NGƯỠNG LIÊN TỤC (không đứt quãng) mà mô hình có lợi ích
    ròng cao hơn cả 2 chiến lược cực đoan. QUAN TRỌNG: không được đơn giản
    lấy min/max của TẤT CẢ các điểm "hữu ích" — nếu đường Net Benefit cắt
    qua lại nhiều lần (thường gặp khi mô hình phân biệt kém, ví dụ AUC gần
    0.5), khoảng [min, max] đó có thể chứa nhiều điểm Ở GIỮA không thực sự
    hữu ích, khiến tuyên bố "hữu ích trong khoảng X%-Y%" bị phóng đại."""
    segments = []
    seg_start = None
    prev_t = None
    for t, u in zip(thresholds, useful_mask):
        if u and seg_start is None:
            seg_start = t
        elif not u and seg_start is not None:
            segments.append((seg_start, prev_t))
            seg_start = None
        prev_t = t
    if seg_start is not None:
        segments.append((seg_start, prev_t))
    return segments


def decision_curve_analysis(disease, thresholds=None):
    """Decision Curve Analysis (Vickers & Elkin, 2006) — trả lời câu hỏi lâm
    sàng thực tế: "Ở ngưỡng nguy cơ nào thì dùng mô hình này TỐT HƠN" so với
    2 chiến lược cực đoan (a) Treat All — coi mọi người đều nguy cơ cao, ai
    cũng can thiệp/xét nghiệm thêm; (b) Treat None — không ai được can thiệp.

    Net Benefit tại ngưỡng pt:
        NB_model = (TP/n) - (FP/n) * (pt / (1-pt))
        NB_all   = prevalence - (1-prevalence) * (pt / (1-pt))
        NB_none  = 0

    Mô hình có giá trị lâm sàng thật ở đúng những ngưỡng pt mà đường NB_model
    nằm TRÊN cả NB_all và NB_none — nếu không, dùng mô hình không tốt hơn
    (thậm chí tệ hơn) so với can thiệp cho tất cả hoặc không ai cả."""
    if thresholds is None:
        thresholds = np.arange(0.01, 0.91, 0.01)

    y_prob, y_true, _ = official_oof_prob(disease)  # Nested Outer OOF — chính thức
    n = len(y_true)
    prevalence = float(y_true.mean())

    curves = {"threshold": [], "net_benefit_model": [], "net_benefit_all": [], "net_benefit_none": []}
    for pt in thresholds:
        y_pred = (y_prob >= pt).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        odds = pt / (1 - pt)

        nb_model = (tp / n) - (fp / n) * odds
        nb_all = prevalence - (1 - prevalence) * odds
        nb_none = 0.0

        curves["threshold"].append(float(pt))
        curves["net_benefit_model"].append(float(nb_model))
        curves["net_benefit_all"].append(float(nb_all))
        curves["net_benefit_none"].append(nb_none)

    # Tìm các đoạn ngưỡng LIÊN TỤC mà mô hình thực sự có lợi (NB_model > NB_all
    # VÀ NB_model > NB_none) — KHÔNG lấy min/max của mọi điểm hữu ích rời rạc.
    useful_mask = [
        m > a and m > no for m, a, no in
        zip(curves["net_benefit_model"], curves["net_benefit_all"], curves["net_benefit_none"])
    ]
    segments = _find_contiguous_useful_segments(curves["threshold"], useful_mask)
    largest = max(segments, key=lambda s: s[1] - s[0]) if segments else None
    n_useful_points = sum(useful_mask)
    n_total_points = len(useful_mask)

    return {
        "disease": disease, "prevalence": prevalence, "curves": curves,
        "useful_segments": [[float(a), float(b)] for a, b in segments],
        "useful_threshold_min": float(largest[0]) if largest else None,
        "useful_threshold_max": float(largest[1]) if largest else None,
        "useful_range_width": (largest[1] - largest[0]) if largest else 0.0,
        "n_useful_points": int(n_useful_points),
        "n_total_points": int(n_total_points),
        "interpretation": (
            (
                f"Mô hình có lợi ích lâm sàng ròng cao hơn cả 2 chiến lược cực đoan (Treat All/Treat "
                f"None) LIÊN TỤC trong khoảng ngưỡng nguy cơ {largest[0]*100:.0f}%-{largest[1]*100:.0f}%"
                + (f" (và thêm {len(segments)-1} đoạn nhỏ khác không liên tục — xem 'useful_segments')"
                   if len(segments) > 1 else "")
                + "."
            )
            if largest else
            "Mô hình KHÔNG cho thấy lợi ích ròng vượt trội so với Treat All/Treat None ở bất kỳ "
            "ngưỡng nào trong khoảng khảo sát — cần thận trọng khi khuyến nghị áp dụng lâm sàng."
        ),
    }


def bootstrap_auc_ci(disease, n_bootstrap=1000, ci=0.95, random_state=RANDOM_STATE):
    """[REVISION V2] Đây là CONDITIONAL OOF BOOTSTRAP CI — có điều kiện trên bộ dự đoán OOF đã có,
    KHÔNG phản ánh biến thiên do chia fold/chọn mô hình/huấn luyện (xem repeated_nested_cv.py).
    Khoảng tin cậy Bootstrap cho ROC-AUC, Brier Score, VÀ F1-Score của mô
    hình tốt nhất (Track B / đầy đủ) — resample có hoàn lại n_bootstrap lần
    trên xác suất OUT-OF-FOLD (toàn bộ N, không chỉ 20% test như phiên bản
    trước — khoảng tin cậy vì vậy hẹp/đáng tin cậy hơn). Cả 3 chỉ số dùng
    CHUNG một bộ chỉ số resample mỗi lần lặp (không resample riêng từng chỉ
    số) — đúng thực hành thống kê chuẩn cho bootstrap đa chỉ số, và cho phép
    so sánh trực tiếp mức độ "rộng/hẹp" của CI giữa các chỉ số trên cùng dữ
    liệu. Trả lời trực tiếp câu hỏi "X = giá trị nào ± bao nhiêu?" thay vì chỉ
    báo cáo 1 con số điểm cho từng chỉ số."""
    y_prob, y_true, _ = official_oof_prob(disease)  # Nested Outer OOF — chính thức

    rng = np.random.RandomState(random_state)
    n = len(y_true)
    boot_aucs, boot_briers, boot_f1s = [], [], []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:  # tránh lỗi nếu mẫu bootstrap chỉ toàn 1 lớp
            continue
        boot_aucs.append(roc_auc_score(yt, yp))
        boot_briers.append(brier_score_loss(yt, yp))
        boot_f1s.append(f1_score(yt, (yp >= 0.5).astype(int), zero_division=0))

    def _summarize(point_val, boot_vals, name, higher_is_better=True):
        boot_arr = np.array(boot_vals)
        alpha = (1 - ci) / 2
        lo, hi = np.percentile(boot_arr, [alpha * 100, (1 - alpha) * 100])
        return {
            f"{name}_point": float(point_val),
            f"{name}_ci_lower": float(lo),
            f"{name}_ci_upper": float(hi),
            f"{name}_bootstrap_std": float(boot_arr.std()),
            f"{name}_summary_str": f"{point_val:.4f} (95% CI: {lo:.4f}–{hi:.4f})",
        }

    point_auc = roc_auc_score(y_true, y_prob)
    point_brier = brier_score_loss(y_true, y_prob)
    point_f1 = f1_score(y_true, (y_prob >= 0.5).astype(int), zero_division=0)

    result = {"disease": disease, "source": "nested_cv_outer_oof", "ci_level": ci, "n_bootstrap": len(boot_aucs),
              # REVISION V2 (Phase 1A): đổi định nghĩa cho đúng bản chất của phương pháp.
              "ci_type": "Conditional OOF Bootstrap Confidence Interval",
              "conditioning": ("Có điều kiện trên bộ dự đoán Nested Outer OOF đã sinh ra (một cách chia fold, một lần chọn "
                               "mô hình, một seed). Chỉ phản ánh biến thiên lấy mẫu của các hàng trong tập dự đoán này."),
              "not_interpretable_as": ("KHÔNG phải độ bất định của toàn bộ quy trình huấn luyện/chọn mô hình/chia fold, "
                                       "và không phải khoảng tin cậy cho hiệu năng trên quần thể mới. Xem "
                                       "reports/experiments/repeated_nested_cv/ cho đánh giá biến thiên quy trình."),
              "process_level_uncertainty_artifact": "reports/experiments/repeated_nested_cv/research/"}
    result.update(_summarize(point_auc, boot_aucs, "auc"))
    result.update(_summarize(point_brier, boot_briers, "brier"))
    result.update(_summarize(point_f1, boot_f1s, "f1"))

    # Giữ tương thích ngược với tên trường cũ (chỉ AUC) cho code/Dashboard đã có
    result["point_auc"] = result["auc_point"]
    result["ci_lower"] = result["auc_ci_lower"]
    result["ci_upper"] = result["auc_ci_upper"]
    result["bootstrap_std"] = result["auc_bootstrap_std"]
    result["summary_str"] = result["auc_summary_str"]

    return result


# ---------------------------------------------------------------------------
# 3g. OOF/CV-BASED CONFORMAL PREDICTION — thay vì chỉ đưa ra 1 xác suất điểm
#     (vd. "72%"), tính TẬP DỰ ĐOÁN nhắm tới một mức ĐỘ PHỦ MỤC TIÊU 1-alpha
#     (vd. 90%): tập dự đoán được kỳ vọng chứa nhãn thật với xác suất xấp xỉ
#     1-alpha — đây là điểm khác biệt về mục đích so với Calibration Curve
#     (mục 4.1), vốn không cho ước lượng ở mức từng cá nhân (per-instance).
#
#     LƯU Ý VỀ PHƯƠNG PHÁP LUẬN (quan trọng, tránh diễn giải quá mức):
#     Đây KHÔNG phải Split Conformal Prediction kinh điển (Vovk et al., 2005)
#     đúng nghĩa. Split Conformal chuẩn yêu cầu MỘT mô hình cố định, fit trên
#     tập train, rồi hiệu chỉnh trên MỘT tập calibration riêng, độc lập,
#     "exchangeable" với dữ liệu mới — từ đó có đảm bảo phủ hữu hạn mẫu
#     (finite-sample) chứng minh được bằng lý thuyết.
#     Ở đây, "tập hiệu chỉnh" là xác suất Out-Of-Fold GỘP LẠI từ 5 fold CV,
#     tức là được sinh ra bởi 5 MÔ HÌNH KHÁC NHAU (một mô hình mỗi fold),
#     không phải một mô hình cố định duy nhất. Vì vậy giả định exchangeability
#     mà chứng minh lý thuyết của conformal prediction dựa vào chỉ đúng một
#     cách XẤP XỈ, không chính xác tuyệt đối — nên đây được gọi đúng là
#     "OOF/CV-based conformal prediction" (một biến thể xấp xỉ, thực dụng,
#     phổ biến trong thực hành khi không đủ dữ liệu để tách riêng một tập
#     calibration hold-out), KHÔNG mang đảm bảo hình thức (distribution-free
#     guarantee) như Split Conformal kinh điển. Độ phủ thực tế của phương
#     pháp này được KIỂM CHỨNG THỰC NGHIỆM (empirical coverage), không suy ra
#     từ một định lý — xem "empirical_coverage" trong kết quả trả về, được kỳ
#     vọng xấp xỉ (≈) mức mục tiêu 1-alpha (vd. ≈90%) trên dữ liệu này, chứ
#     không được khẳng định là một đảm bảo đã được chứng minh.
#
#     Điểm phi tuân thủ (nonconformity score) cho nhãn thật y tại xác suất
#     dự đoán p: s = 1 - p nếu y=1, s = p nếu y=0 (càng nhỏ càng "phù hợp").
#     Ngưỡng q_hat = phân vị hiệu chỉnh hữu hạn mẫu ⌈(n+1)(1-alpha)⌉/n của
#     các s trên toàn bộ dữ liệu OOF. Với bệnh nhân mới có xác suất p: tập
#     dự đoán = {nhãn c sao cho non-conformity score của c tại p ≤ q_hat}.
#     Kết quả cho mỗi bệnh nhân thuộc đúng MỘT trong BA loại, được phân biệt
#     RÕ RÀNG và không gộp chung:
#       - {1} hoặc {0}  -> "certain" (chắc chắn dương/âm)
#       - {0,1}         -> "uncertain" (KHÔNG CHẮC CHẮN — mô hình không đủ
#                          tin cậy để kết luận dứt khoát cho ca này)
#       - {}  (RỖNG)    -> "empty" — loại RIÊNG BIỆT, KHÔNG được tính gộp
#                          vào "uncertain" lẫn "negative/certain". Xảy ra khi
#                          q_hat < 0,5 (thường gặp khi mô hình phân biệt rất
#                          tốt, AUC cao), ở đúng vùng xác suất dự đoán quanh
#                          0,5: đây là hiện tượng đã biết, được ghi nhận
#                          trong chính bài báo gốc (Sadinle, Lei & Wasserman,
#                          2019, "Least Ambiguous Set-Valued Classifiers with
#                          Bounded Error Levels"), nghĩa là ca này "khác
#                          thường" so với MỌI ca trong tập hiệu chỉnh ở CẢ HAI
#                          giả thuyết — một dạng không chắc chắn khác về bản
#                          chất so với {0,1}, không phải lỗi cài đặt.
# ---------------------------------------------------------------------------
def _conformal_qhat(scores, alpha):
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def conformal_prediction_analysis(disease, alpha=0.10):
    y_prob, y_true, _ = official_oof_prob(disease)  # Nested Outer OOF — chính thức

    # Non-conformity score của ĐÚNG nhãn thật mỗi điểm (dùng làm "tập hiệu chỉnh")
    scores_true_label = np.where(y_true == 1, 1 - y_prob, y_prob)
    q_hat = _conformal_qhat(scores_true_label, alpha)

    # Với mỗi điểm, kiểm tra nhãn nào (0 và/hoặc 1) lọt vào tập dự đoán
    score_if_1 = 1 - y_prob   # non-conformity nếu giả sử nhãn là 1
    score_if_0 = y_prob       # non-conformity nếu giả sử nhãn là 0
    in_set_1 = score_if_1 <= q_hat
    in_set_0 = score_if_0 <= q_hat

    set_size = in_set_1.astype(int) + in_set_0.astype(int)
    n_certain = int((set_size == 1).sum())
    n_uncertain = int((set_size == 2).sum())
    n_empty = int((set_size == 0).sum())  # có thể >0 nếu q_hat<0,5 (Sadinle et al. 2019) — xem comment đầu hàm

    # Kiểm định độ phủ thực nghiệm: tỉ lệ nhãn thật nằm trong tập dự đoán của chính nó
    true_in_set = np.where(y_true == 1, in_set_1, in_set_0)
    empirical_coverage = float(true_in_set.mean())

    return {
        "disease": disease, "alpha": alpha, "target_coverage": 1 - alpha,
        "q_hat": q_hat, "n_total": len(y_true),
        "n_certain": n_certain, "n_uncertain": n_uncertain, "n_empty": n_empty,
        "pct_uncertain": float(n_uncertain / len(y_true)),
        "pct_empty": float(n_empty / len(y_true)),
        "empirical_coverage": empirical_coverage,
        "source": "nested_cv_outer_oof",
        "methodology": "nested_cv_oof_conformal_style",  # CV/OOF-based conformal-style — KHÔNG phải Split Conformal kinh điển, xem comment đầu file
        "interpretation": (
            f"Ở mức tin cậy mục tiêu {(1-alpha)*100:.0f}% (OOF/CV-based conformal prediction), "
            f"{n_uncertain}/{len(y_true)} bệnh nhân ({n_uncertain/len(y_true)*100:.1f}%) rơi vào "
            f"vùng KHÔNG CHẮC CHẮN (tập dự đoán {{0,1}}) — mô hình không đủ tin cậy để kết luận "
            f"dứt khoát cho đúng những ca này. Đây là loại RIÊNG, khác với tập RỖNG bên dưới."
            + (f" Tách biệt: {n_empty} ca khác ({n_empty/len(y_true)*100:.1f}%) rơi vào tập RỖNG "
               "{} — vùng xác suất dự đoán quanh 0,5 mà mô hình 'khác thường' so với MỌI ca hiệu "
               "chỉnh ở cả 2 giả thuyết (hiện tượng đã biết khi mô hình phân biệt tốt, q_hat<0,5), "
               "KHÔNG được gộp chung với nhóm 'không chắc chắn' hay 'âm tính' ở trên."
               if n_empty > 0 else " Không có ca nào rơi vào tập rỗng ở ngưỡng alpha này.")
            + f" Độ phủ thực nghiệm đo được xấp xỉ {empirical_coverage*100:.1f}% "
            + ("(khớp với" if abs(empirical_coverage - (1 - alpha)) < 0.02 else "(lệch nhẹ so với")
            + f" mức mục tiêu {(1-alpha)*100:.0f}%). Đây là một con số đo được TRÊN chính dữ liệu "
            "OOF này, không phải một đảm bảo lý thuyết hình thức (distribution-free guarantee) như "
            "Split Conformal Prediction kinh điển — vì tập hiệu chỉnh ở đây gộp từ nhiều mô hình "
            "khác nhau (5 fold), nên chỉ coi là một kiểm chứng thực nghiệm, không phải một chứng "
            "minh toán học cho dữ liệu tương lai."
        ),
    }


def conformal_predict_single(disease, y_prob, alpha=0.10, q_hat=None):
    """Áp dụng Conformal Prediction cho 1 bệnh nhân MỚI (dùng trên Dashboard),
    với q_hat đã tính sẵn từ conformal_prediction_analysis (tránh tính lại
    q_hat mỗi lần dự đoán — q_hat chỉ phụ thuộc dữ liệu OOF, không phụ thuộc
    bệnh nhân mới)."""
    if q_hat is None:
        q_hat = conformal_prediction_analysis(disease, alpha=alpha)["q_hat"]
    in_set_1 = (1 - y_prob) <= q_hat
    in_set_0 = y_prob <= q_hat
    if in_set_1 and in_set_0:
        return "uncertain", q_hat
    elif in_set_1:
        return "positive", q_hat
    elif in_set_0:
        return "negative", q_hat
    return "empty", q_hat  # không nên xảy ra


def build_benchmark_table():
    for disease in DISEASE_CONFIGS:
        meta_path = os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json")
        if not os.path.exists(meta_path):
            raise NestedCVArtifactError(
                f"Nested CV artifacts not found. Run training before generating "
                f"official benchmark (missing {meta_path})."
            )
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        official = official_nested_metrics(meta)  # raise loudly nếu thiếu nested_metrics
        BENCHMARK_TABLE[disease]["own_auc"] = official["roc_auc"]
        BENCHMARK_TABLE[disease]["own_model"] = meta["best_model_name"]
        BENCHMARK_TABLE[disease]["evaluation_method"] = "Nested CV"
        BENCHMARK_TABLE[disease]["outer_splits"] = official["outer_splits"]
        BENCHMARK_TABLE[disease]["inner_splits"] = official["inner_splits"]
        BENCHMARK_TABLE[disease]["is_official_performance"] = True
    return BENCHMARK_TABLE


# ---------------------------------------------------------------------------
def run_all():
    out = {}
    for disease in DISEASE_CONFIGS:
        print(f"\n===== Đánh giá chuyên sâu: {disease} =====")
        print("  -> Calibration & Brier Score...")
        calib = calibration_analysis(disease)
        print(f"     Brier Score = {calib['brier_score']:.4f}")

        print("  -> Error Analysis theo phân nhóm...")
        err = error_analysis(disease)

        print("  -> McNemar Test (mô hình #1 vs #2)...")
        mcnemar = mcnemar_test(disease)
        print(f"     {mcnemar['best_model']} vs {mcnemar['second_model']}: p={mcnemar['p_value']:.4f}")

        print("  -> DeLong Test (so sánh AUC #1 vs #2)...")
        delong = delong_test(disease)
        print(f"     AUC {delong['auc_best']:.4f} vs {delong['auc_second']:.4f}: p={delong['p_value']:.4f}")

        print("  -> Precision-Recall Curve + Average Precision...")
        pr_curve = pr_curve_analysis(disease)
        print(f"     AP={pr_curve['average_precision']:.4f} (baseline={pr_curve['baseline_positive_rate']:.4f})")

        print("  -> SHAP Interaction (tương tác giữa 2 đặc trưng)...")
        shap_interaction = shap_interaction_analysis(disease)
        print(f"     {'Hỗ trợ' if shap_interaction['supported'] else 'KHÔNG hỗ trợ'}: {shap_interaction['interpretation']}")

        print("  -> Nested Stratified 5-Fold Cross-Validation (outer/inner)...")
        cv5 = cross_validation_analysis(disease, n_splits=5)
        print(f"     Outer AUC = {cv5['mean_outer_roc_auc']:.4f} ± {cv5['std_outer_roc_auc']:.4f} (Nested Outer OOF chính thức={cv5['nested_outer_roc_auc_pooled']:.4f})")

        print("  -> Ablation Study...")
        ablation = ablation_study(disease)
        for s in ablation["stages"]:
            print(f"     {s['stage']}: AUC={s['roc_auc']:.4f}")

        print("  -> Fairness Analysis (giới tính, độ tuổi)...")
        fairness = fairness_analysis(disease)
        print(f"     {fairness['fairness_flag']}")

        print("  -> Robustness Analysis (nhiễu dữ liệu)...")
        robustness = robustness_analysis(disease)
        print(f"     {robustness['robustness_flag']}")

        print("  -> Bootstrap CI cho AUC...")
        boot_ci = bootstrap_auc_ci(disease)
        print(f"     AUC = {boot_ci['summary_str']}")

        print("  -> Conformal Prediction (tập dự đoán có đảm bảo độ phủ)...")
        conformal = conformal_prediction_analysis(disease, alpha=0.10)
        print(f"     {conformal['n_uncertain']}/{conformal['n_total']} không chắc chắn ({conformal['pct_uncertain']*100:.1f}%), độ phủ={conformal['empirical_coverage']*100:.1f}%")

        print("  -> Decision Curve Analysis...")
        dca = decision_curve_analysis(disease)
        print(f"     {dca['interpretation']}")

        fair_mitigation = None
        if DISEASE_CONFIGS[disease].get("gender_col"):
            print("  -> Fairness Mitigation (ngưỡng theo nhóm)...")
            fair_mitigation = fairness_mitigation_group_threshold(disease)
            print(f"     FPR Gap: {fair_mitigation['before']['fpr_gap']:.4f} -> {fair_mitigation['after']['fpr_gap']:.4f}")

        out[disease] = {
            "calibration": calib,
            "error_analysis": err,
            "bootstrap_ci": boot_ci,
            "conformal_prediction": conformal,
            "decision_curve": dca,
            "fairness_mitigation": fair_mitigation,
            "mcnemar": mcnemar,
            "delong": delong,
            "pr_curve": pr_curve,
            "shap_interaction": shap_interaction,
            "cross_validation_5fold": cv5,
            "ablation": ablation,
            "fairness": fairness,
            "robustness": robustness,
        }

    benchmark = build_benchmark_table()
    out["benchmark"] = benchmark

    with open(os.path.join(REPORTS_DIR, "advanced_evaluation.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print("\nĐã lưu reports/advanced_evaluation.json")
    return out


if __name__ == "__main__":
    run_all()
