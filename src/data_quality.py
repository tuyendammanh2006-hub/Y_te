"""
data_quality.py
================
"Dataset Health Report" — mô-đun đóng góp phương pháp luận: thay vì pipeline
chỉ có Dataset → Train → Accuracy, hệ thống có thêm bước KIỂM TRA CHẤT LƯỢNG
DỮ LIỆU TRƯỚC KHI HUẤN LUYỆN:

    Dataset → Data Quality Check → Label Validity Check → Univariate Leakage Risk Screening
            → Model Training → Evaluation

6 kiểm tra được thực hiện tự động cho MỌI bệnh (config-driven). Mỗi kiểm tra
có TIÊU CHÍ ĐỊNH LƯỢNG rõ ràng (khai báo trong THRESHOLDS bên dưới) — mọi kết
luận Pass/Warning/Fail đều truy ngược được về một con số cụ thể, không phải
nhận định chủ quan.

Điểm tổng hợp "Dataset Health Score" (0-100) là một chỉ số HEURISTIC (do
nhóm tự định nghĩa trọng số theo mức độ quan trọng chủ quan của từng kiểm
tra bên dưới), KHÔNG phải một chỉ số đã được chuẩn hoá/kiểm định trong tài
liệu khoa học — dùng để hội đồng nắm bắt nhanh tổng quan, không nên diễn
giải như một phép đo khách quan, tuyệt đối.
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pointbiserialr, mannwhitneyu
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

from config import DISEASE_CONFIGS, RAW_DIR, PROCESSED_DIR, REPORTS_DIR
from data_pipeline import load_raw, clean, build_preprocessor, get_feature_frame, get_label, get_feature_names

PASS, WARN, FAIL, NA = "✅ Pass", "⚠️ Warning", "❌ Fail", "ℹ️ N/A"

# ---------------------------------------------------------------------------
# TIÊU CHÍ ĐỊNH LƯỢNG — mọi kết luận Pass/Warning/Fail đều dựa trên các
# ngưỡng khai báo tường minh dưới đây (không có ngưỡng "ẩn" trong code).
# ---------------------------------------------------------------------------
THRESHOLDS = {
    "missing_pct":     {"pass": 1.0,  "warn": 5.0},   # % ô thiếu dữ liệu (theo cột tệ nhất)
    "duplicate_pct":   {"pass": 0.5,  "warn": 1.0},   # % dòng trùng lặp trong dữ liệu thô
    "minority_pct":    {"pass": 20.0, "warn": 5.0},   # % lớp thiểu số (đảo ngược: cao hơn = tốt hơn)
    "leakage_auc":     {"warn": 0.90, "fail": 0.98},  # AUC của 1 đặc trưng đơn lẻ với nhãn
    "label_validity_d":   0.2,   # Cohen's d — ngưỡng "negligible effect" theo quy ước Cohen (1988)
    "label_validity_auc": 0.6,   # AUC(feature đơn lẻ → nhãn) — dưới mức này coi như không phân biệt được
    "label_validity_p":   0.05,  # mức ý nghĩa thống kê (Mann-Whitney U test)
    "top_k_importance":   8,     # Top-K theo Mutual Information để đối chiếu Feature Importance Consistency
}

# Trọng số Dataset Health Score (0-100), tổng = 100. LƯU Ý: đây là trọng số
# HEURISTIC do nhóm tự đặt theo mức độ quan trọng chủ quan, không phải một
# công thức đã được kiểm định/chuẩn hoá — xem docstring đầu file.
HEALTH_SCORE_WEIGHTS = {
    "Missing Values": 15,
    "Duplicate Rows": 15,
    "Class Balance": 15,
    "Univariate Leakage Risk Screening": 20,
    "Label Validity": 25,
    "Feature Importance Consistency": 10,
}
STATUS_SCORE_FRACTION = {PASS: 1.0, WARN: 0.5, FAIL: 0.0}


def cohens_d(group1, group2):
    """Cohen's d cho 2 mẫu độc lập (pooled standard deviation)."""
    n1, n2 = len(group1), len(group2)
    var1, var2 = group1.var(ddof=1), group2.var(ddof=1)
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    if pooled_std == 0:
        return 0.0
    return (group1.mean() - group2.mean()) / pooled_std


# ---------------------------------------------------------------------------
# 1. MISSING VALUES — Tiêu chí: % ô thiếu ở cột tệ nhất. Pass <1%, Warn 1-5%, Fail >5%.
# ---------------------------------------------------------------------------
def check_missing_values(raw_df, relevant_cols=None):
    scoped = raw_df[relevant_cols] if relevant_cols else raw_df
    miss_pct = (scoped.isna().sum() / len(scoped) * 100)
    worst = float(miss_pct.max())
    th = THRESHOLDS["missing_pct"]
    status = PASS if worst < th["pass"] else (WARN if worst < th["warn"] else FAIL)
    scope_note = f" (chỉ xét {len(scoped.columns)} cột thực sự dùng làm đầu vào/nhãn, không tính toàn bộ cột thô)" if relevant_cols else ""
    return {
        "check": "Missing Values", "status": status,
        "criterion": f"Pass: <{th['pass']}% | Warning: {th['pass']}-{th['warn']}% | Fail: >{th['warn']}% (cột thiếu nhiều nhất){scope_note}",
        "detail": f"Cột thiếu nhiều nhất: {miss_pct.idxmax() if worst > 0 else 'không có'} ({worst:.2f}%)",
        "metric_value": round(worst, 2),
    }


# ---------------------------------------------------------------------------
# 2. DUPLICATE ROWS — Tiêu chí: % dòng trùng lặp. Pass <0.5%, Warn 0.5-1%, Fail >1%.
# ---------------------------------------------------------------------------
def check_duplicates(raw_df):
    n_dup = int(raw_df.duplicated().sum())
    pct = n_dup / len(raw_df) * 100
    th = THRESHOLDS["duplicate_pct"]
    status = PASS if pct < th["pass"] else (WARN if pct < th["warn"] else FAIL)
    note = (
        " Các bản ghi trùng lặp đã được loại bỏ tự động trong bước tiền xử lý "
        "(`clean()` → `drop_duplicates()`); hệ thống vẫn ghi nhận và báo cáo hiện tượng "
        "này ở đây để đảm bảo tính minh bạch và khả năng kiểm toán (audit) dữ liệu, "
        "không chỉ âm thầm sửa lỗi."
        if n_dup > 0 else ""
    )
    return {
        "check": "Duplicate Rows", "status": status,
        "criterion": f"Pass: <{th['pass']}% | Warning: {th['pass']}-{th['warn']}% | Fail: >{th['warn']}% dòng trùng lặp",
        "detail": f"{n_dup:,} dòng trùng lặp ({pct:.2f}%).{note}",
        "metric_value": round(pct, 2),
    }


# ---------------------------------------------------------------------------
# 3. CLASS BALANCE — Tiêu chí: % lớp thiểu số. Pass >=20% (tối đa lệch 80:20),
#    Warn 5-20%, Fail <5%.
# ---------------------------------------------------------------------------
def check_class_balance(y):
    pos_rate = y.mean()
    minority = min(pos_rate, 1 - pos_rate) * 100
    th = THRESHOLDS["minority_pct"]
    status = PASS if minority >= th["pass"] else (WARN if minority >= th["warn"] else FAIL)
    return {
        "check": "Class Balance", "status": status,
        "criterion": f"Pass: lớp thiểu số ≥{th['pass']}% | Warning: {th['warn']}-{th['pass']}% | Fail: <{th['warn']}% (tỉ lệ lệch hơn {100-th['warn']:.0f}:{th['warn']:.0f})",
        "detail": f"Tỉ lệ lớp thiểu số: {minority:.1f}% "
                  f"({'cân bằng tốt' if status==PASS else 'mất cân bằng — khuyến nghị class_weight/SMOTE khi huấn luyện'})",
        "metric_value": round(minority, 2),
    }


# ---------------------------------------------------------------------------
# 4. LEAKAGE RISK — Tiêu chí: AUC của 1 đặc trưng đơn lẻ (dùng trực tiếp làm
#    điểm số) với nhãn. Fail nếu >0.98 (gần như là bản sao của nhãn), Warn nếu
#    0.90-0.98 (đáng ngờ, cần xem xét), Pass nếu <0.90.
# ---------------------------------------------------------------------------
def check_leakage_risk(X, y, cfg):
    th = THRESHOLDS["leakage_auc"]
    aucs = []

    # Đặc trưng số: dùng trực tiếp giá trị làm điểm số cho AUC đơn biến
    for col in cfg["numeric_features"]:
        if col not in X.columns:
            continue
        vals = X[col].fillna(X[col].median())
        try:
            auc = roc_auc_score(y, vals)
            auc = max(auc, 1 - auc)
            aucs.append((col, round(float(auc), 4)))
        except Exception:
            continue

    # Đặc trưng hạng mục: trước đây KHÔNG được quét (lỗ hổng đã phát hiện khi
    # code review) — nay mã hoá one-hot rồi kiểm tra AUC của TỪNG dummy, vì
    # bản thân cột hạng mục gốc (vd. "cholesterol" 3 mức) không thể đưa thẳng
    # vào roc_auc_score như một điểm số liên tục có hướng rõ ràng.
    for col in cfg["categorical_features"]:
        if col not in X.columns:
            continue
        try:
            dummies = pd.get_dummies(X[col].fillna(X[col].mode().iloc[0]), prefix=col)
            for dummy_col in dummies.columns:
                auc = roc_auc_score(y, dummies[dummy_col])
                auc = max(auc, 1 - auc)
                aucs.append((dummy_col, round(float(auc), 4)))
        except Exception:
            continue

    fails = [a for a in aucs if a[1] > th["fail"]]
    warns = [a for a in aucs if th["warn"] < a[1] <= th["fail"]]
    status = FAIL if fails else (WARN if warns else PASS)
    detail = (
        f"Đặc trưng nghi ngờ RÒ RỈ (AUC>{th['fail']}): {fails}" if fails else
        f"Đặc trưng đáng chú ý (AUC {th['warn']}-{th['fail']}): {warns}" if warns else
        f"Không có đặc trưng đơn lẻ nào (số hoặc hạng mục, kể cả sau one-hot) vượt ngưỡng {th['warn']} AUC với nhãn"
    )
    return {
        "check": "Univariate Leakage Risk Screening", "status": status,
        "criterion": f"Pass: mọi đặc trưng đơn lẻ (số + hạng mục sau one-hot) có AUC≤{th['warn']} với nhãn | Warning: {th['warn']}-{th['fail']} | Fail: >{th['fail']} (gần như bản sao của nhãn)",
        "detail": detail,
        "metric_value": max([a[1] for a in aucs]) if aucs else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. LABEL VALIDITY — kiểm tra quan trọng nhất. Với mỗi biến ĐỊNH NGHĨA ra
#    bệnh (defining_features), tính Cohen's d + AUC đơn biến + Mann-Whitney U
#    test. Một đặc trưng được coi là "có khác biệt có ý nghĩa" nếu:
#        p < 0.05  VÀ  (|Cohen's d| >= 0.2  HOẶC  AUC >= 0.6)
#    Pass nếu MỌI biến định nghĩa đều có ý nghĩa; Fail nếu KHÔNG biến nào;
#    Warning nếu kết quả hỗn hợp.
# ---------------------------------------------------------------------------
def check_label_validity(df, cfg):
    defining = cfg.get("defining_features", [])
    d_th = THRESHOLDS["label_validity_d"]
    auc_th = THRESHOLDS["label_validity_auc"]
    p_th = THRESHOLDS["label_validity_p"]

    results = []
    for feat in defining:
        if feat not in df.columns:
            continue
        pos = df.loc[df["_label"] == 1, feat]
        neg = df.loc[df["_label"] == 0, feat]
        r, _ = pointbiserialr(df["_label"], df[feat])
        d = cohens_d(pos, neg)
        auc = roc_auc_score(df["_label"], df[feat].fillna(df[feat].median()))
        auc = max(auc, 1 - auc)
        u_stat, p_mw = mannwhitneyu(pos, neg, alternative="two-sided")

        is_significant = (p_mw < p_th) and (abs(d) >= d_th or auc >= auc_th)
        conclusion = "Có khác biệt có ý nghĩa" if is_significant else "Không có khác biệt có ý nghĩa"

        results.append({
            "feature": feat, "cohens_d": round(float(d), 4), "auc": round(float(auc), 4),
            "mannwhitney_p": float(p_mw), "pearson_r": round(float(r), 4),
            "mean_positive": round(float(pos.mean()), 2), "mean_negative": round(float(neg.mean()), 2),
            "significant": bool(is_significant), "conclusion": conclusion,
        })

    # Hiệu chỉnh đa kiểm định (Bonferroni): chạy nhiều phép Mann-Whitney U trên
    # cùng 1 bộ dữ liệu (1 phép/biến định nghĩa) làm tăng xác suất "false
    # positive ngẫu nhiên" nếu không hiệu chỉnh ngưỡng ý nghĩa. Với m phép
    # kiểm định trong "họ" (family) này, ngưỡng Bonferroni = 0.05 / m.
    m = len(results)
    bonferroni_alpha = p_th / m if m > 0 else p_th
    for r in results:
        r["significant_after_bonferroni"] = bool(r["mannwhitney_p"] < bonferroni_alpha)

    n_significant = sum(1 for r in results if r["significant"])
    if len(results) == 0:
        status = PASS
    elif n_significant == len(results):
        status = PASS
    elif n_significant == 0:
        status = FAIL
    else:
        status = WARN

    detail_lines = [f"{r['feature']}: Cohen's d={r['cohens_d']}, AUC={r['auc']}, "
                     f"Mann-Whitney p={r['mannwhitney_p']:.4g} → {r['conclusion']}" for r in results]
    return {
        "check": "Label Validity", "status": status,
        "criterion": (f"Một biến định nghĩa được coi là 'có khác biệt có ý nghĩa' nếu "
                      f"Mann-Whitney p<{p_th} VÀ (|Cohen's d|≥{d_th} HOẶC AUC≥{auc_th}). "
                      f"Pass: mọi biến định nghĩa đạt tiêu chí | Fail: không biến nào đạt | Warning: hỗn hợp."),
        "detail": " | ".join(detail_lines),
        "raw_results": results,
        "bonferroni_alpha": round(bonferroni_alpha, 5),
        "bonferroni_note": (
            f"Hiệu chỉnh đa kiểm định (Bonferroni) cho {m} phép Mann-Whitney U trong họ kiểm định "
            f"này: ngưỡng ý nghĩa sau hiệu chỉnh = 0,05/{m} = {bonferroni_alpha:.5f} thay vì 0,05."
        ),
        "warning_message": (
            f"Nhãn có dấu hiệu KHÔNG nhất quán với các biến định nghĩa lâm sàng cốt lõi "
            f"({', '.join(defining)}): Cohen's d < {d_th} (negligible effect theo quy ước Cohen, 1988) "
            f"và AUC đơn biến < {auc_th} ở mọi biến, Mann-Whitney U test không bác bỏ giả thuyết "
            f"H0 (hai nhóm có cùng phân phối). Kết quả dự đoán trên bộ dữ liệu này cần được diễn giải "
            f"như một ca kiểm định Label Validity, không phải một kết quả dự đoán bệnh đáng tin cậy."
        ) if status == FAIL else None,
    }


# ---------------------------------------------------------------------------
# 6. FEATURE IMPORTANCE CONSISTENCY — Tiêu chí: các biến định nghĩa có nằm
#    trong Top-K (mặc định K=8) đặc trưng quan trọng nhất theo Mutual
#    Information không. Pass nếu TẤT CẢ nằm trong Top-K, Fail nếu KHÔNG biến
#    nào, Warning nếu một phần.
# ---------------------------------------------------------------------------
def check_feature_importance_consistency(disease, df, cfg):
    """Các biến ĐỊNH NGHĨA ra bệnh có nằm trong Top-K đặc trưng quan trọng
    nhất theo Mutual Information không?

    Lưu ý: nếu defining_features KHÔNG nằm trong tập đầu vào mô hình (numeric/
    categorical_features) — như trường hợp hypertension_nhanes, nơi BPSysAve/
    BPDiaAve bị loại khỏi đầu vào một cách CÓ CHỦ ĐÍCH để tránh dự đoán vòng
    tròn — kiểm tra này không áp dụng được (không phải lỗi dữ liệu), trả về
    N/A thay vì Fail giả tạo."""
    top_k = THRESHOLDS["top_k_importance"]
    defining = set(cfg.get("defining_features", []))
    if not defining:
        return {"check": "Feature Importance Consistency", "status": PASS,
                "criterion": "Không có defining_features để đối chiếu", "detail": "Bỏ qua kiểm tra này."}

    model_inputs = set(cfg["numeric_features"] + cfg["categorical_features"])
    if not (defining & model_inputs):
        return {
            "check": "Feature Importance Consistency", "status": NA,
            "criterion": f"Không áp dụng: defining_features ({list(defining)}) chủ đích không nằm trong tập đầu vào mô hình.",
            "detail": ("Các biến định nghĩa bị loại khỏi đầu vào mô hình để tránh dự đoán vòng tròn "
                       "(nhãn được suy trực tiếp từ chính các biến này). Đối chiếu 'defining vs. feature "
                       "importance' vì vậy không có ý nghĩa cho cấu hình dữ liệu này — xem Label Validity "
                       "Check để đánh giá tính hợp lệ của nhãn."),
        }

    sample = df.sample(min(20000, len(df)), random_state=42)
    X = get_feature_frame(disease, sample)
    y = get_label(disease, sample)
    preprocessor = build_preprocessor(disease)
    X_t = preprocessor.fit_transform(X)
    if hasattr(X_t, "toarray"):
        X_t = X_t.toarray()
    names = get_feature_names(preprocessor)

    mi = mutual_info_classif(X_t, y, random_state=42)
    mi_df = pd.DataFrame({"feature": names, "mi": mi}).sort_values("mi", ascending=False)
    top_features = set(mi_df.head(top_k)["feature"])

    # So khớp tên biến định nghĩa với Top-K — SỬA LỖI đã phát hiện qua code
    # review: một biến định nghĩa có thể là HẠNG MỤC (vd. "cholesterol"), sau
    # one-hot sẽ có tên "cholesterol_1", "cholesterol_2"... không còn khớp
    # chuỗi chính xác với tên gốc. Coi một biến định nghĩa là "nằm trong
    # Top-K" nếu chính tên đó khớp CHÍNH XÁC (biến số) HOẶC có ít nhất một
    # cột one-hot bắt đầu bằng "{tên biến}_" nằm trong Top-K (biến hạng mục).
    found = [
        f for f in defining
        if f in top_features or any(tf == f or tf.startswith(f + "_") for tf in top_features)
    ]
    status = PASS if len(found) == len(defining) else (WARN if found else FAIL)
    detail = (f"Biến định nghĩa nằm trong Top-{top_k} (theo Mutual Information, đã xử lý đúng "
              f"tên biến hạng mục sau one-hot): {found if found else 'KHÔNG có biến nào'} "
              f"(kỳ vọng: {list(defining)})")
    return {
        "check": "Feature Importance Consistency", "status": status,
        "criterion": f"Pass: mọi biến định nghĩa nằm trong Top-{top_k} theo Mutual Information | "
                     f"Warning: một phần | Fail: không biến nào",
        "detail": detail,
        "top_features": mi_df.head(top_k).to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# DATASET HEALTH SCORE (0-100) — tổng hợp trọng số của 6 kiểm tra trên.
# LƯU Ý: đây là một chỉ số HEURISTIC tự định nghĩa (trọng số ở
# HEALTH_SCORE_WEIGHTS phản ánh mức độ quan trọng CHỦ QUAN mà nhóm gán cho
# từng kiểm tra), không phải một thước đo khách quan/đã chuẩn hoá trong tài
# liệu khoa học. Con số 0-100 hữu ích để so sánh NHANH và TƯƠNG ĐỐI giữa các
# bộ dữ liệu/thời điểm trong cùng đề tài, không nên được trích dẫn như một
# chỉ số tuyệt đối có ý nghĩa bên ngoài bối cảnh này.
# ---------------------------------------------------------------------------
def compute_health_score(checks):
    """Tính điểm 0-100. Kiểm tra ở trạng thái N/A (không áp dụng, không phải
    lỗi) được LOẠI KHỎI cả tử số và mẫu số, để không làm sai lệch điểm theo
    hướng bất lợi hay có lợi giả tạo."""
    applicable = [c for c in checks if c["status"] != NA]
    total_weight = sum(HEALTH_SCORE_WEIGHTS.get(c["check"], 0) for c in applicable)
    earned_total = 0.0
    breakdown = []
    for c in checks:
        weight = HEALTH_SCORE_WEIGHTS.get(c["check"], 0)
        if c["status"] == NA:
            breakdown.append({"check": c["check"], "weight": 0, "status": c["status"], "earned": 0.0})
            continue
        fraction = STATUS_SCORE_FRACTION.get(c["status"], 0.0)
        earned = weight * fraction
        earned_total += earned
        breakdown.append({"check": c["check"], "weight": weight, "status": c["status"], "earned": round(earned, 1)})
    # Quy đổi lại về thang 100 dựa trên tổng trọng số THỰC SỰ áp dụng được
    score = (earned_total / total_weight * 100) if total_weight > 0 else 100.0
    return round(score, 1), breakdown


def run_quality_check(disease):
    cfg = DISEASE_CONFIGS[disease]
    raw = load_raw(disease)
    df = clean(disease, raw)
    X = get_feature_frame(disease, df)
    y = get_label(disease, df)

    relevant_cols = list(dict.fromkeys(
        cfg["numeric_features"] + cfg["categorical_features"] + cfg.get("defining_features", [])
    ))
    relevant_cols = [c for c in relevant_cols if c in raw.columns]

    checks = [
        check_missing_values(raw, relevant_cols=relevant_cols),
        check_duplicates(raw),
        check_class_balance(y),
        check_leakage_risk(X, y, cfg),
        check_label_validity(df, cfg),
        check_feature_importance_consistency(disease, df, cfg),
    ]

    n_fail = sum(1 for c in checks if c["status"] == FAIL)
    n_warn = sum(1 for c in checks if c["status"] == WARN)
    overall = FAIL if n_fail > 0 else (WARN if n_warn > 0 else PASS)

    health_score, breakdown = compute_health_score(checks)

    report = {
        "disease": disease, "label_vi": cfg["label_vi"], "overall_status": overall,
        "health_score": health_score, "health_score_breakdown": breakdown,
        "checks": checks,
    }
    return report


def run_all():
    all_reports = {}
    for disease in DISEASE_CONFIGS:
        print(f"\n===== Dataset Health Report: {disease} =====")
        report = run_quality_check(disease)
        all_reports[disease] = report
        for c in report["checks"]:
            print(f"  [{c['status']}] {c['check']:<32s} — {c['detail']}")
        print(f"  => TỔNG THỂ: {report['overall_status']}  |  Dataset Health Score: {report['health_score']}/100")

    with open(os.path.join(REPORTS_DIR, "data_quality_report.json"), "w", encoding="utf-8") as f:
        json.dump(all_reports, f, ensure_ascii=False, indent=2, default=str)
    print("\nĐã lưu reports/data_quality_report.json")
    return all_reports


if __name__ == "__main__":
    run_all()
