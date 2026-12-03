"""
model_diagnostics.py
=====================
Kiểm tra 3 vấn đề kinh điển của mọi mô hình học máy, cho CẢ Track A (sàng
lọc) và Track B (đầy đủ), tất cả các bệnh — CẬP NHẬT theo phương pháp đánh
giá mới (Stratified 5-Fold CV, Out-Of-Fold; xem docstring train_models.py):

  1. DATA LEAKAGE  — Không còn khái niệm "chồng chéo train/test" vì mô hình
                      triển khai cuối cùng được huấn luyện trên 100% dữ liệu
                      (không có tập test riêng nữa). Rủi ro rò rỉ CỔ ĐIỂN
                      (thống kê của các dòng dùng để đánh giá lọt vào bước
                      tiền xử lý) được CHẶN BẰNG THIẾT KẾ: preprocessor được
                      fit lại từ đầu bên trong MỖI fold (cv_utils.py), không
                      bao giờ dùng thống kê toàn cục cho fold đang được đánh
                      giá. Ở đây chỉ còn kiểm tra TRÙNG LẶP BẢN GHI ngay
                      trong toàn bộ dữ liệu (một rủi ro chất lượng dữ liệu
                      khác — có thể do thu thập trùng bệnh nhân).
  2. OVERFITTING    — so sánh AUC IN-SAMPLE (mô hình cuối, huấn luyện trên
                      100% dữ liệu, dự đoán lại CHÍNH dữ liệu đó — luôn lạc
                      quan) với AUC OUT-OF-FOLD chính thức (mỗi bệnh nhân
                      được dự đoán bởi 1 fold KHÔNG nhìn thấy họ lúc huấn
                      luyện — trung thực). Gap lớn giữa 2 con số này là dấu
                      hiệu overfitting kinh điển, cùng ý nghĩa với Gap
                      train-test trước đây nhưng đáng tin cậy hơn (OOF dùng
                      được 100% cỡ mẫu để đánh giá, không chỉ 20%).
  3. UNDERFITTING   — mô hình có đạt AUC thấp NGAY CẢ ở in-sample không?
                      (thấp -> mô hình chưa học được gì, khác với trường hợp
                      dữ liệu tự thân không có tín hiệu thật, vd. Hypertension
                      Kaggle — cả in-sample lẫn OOF đều ~0.50).

LƯU Ý TƯƠNG THÍCH: để Dashboard không phải sửa nhiều, các trường trả về vẫn
giữ tên cũ "auc_train"/"auc_test"/"gap_train_minus_test", nhưng ý nghĩa nay
là "AUC in-sample"/"AUC Out-Of-Fold"/"Gap in-sample − OOF".

Chạy: python model_diagnostics.py
"""
import os
import json
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score

from config import DISEASE_CONFIGS, MODELS_DIR, REPORTS_DIR
from data_pipeline import load_raw, clean, get_feature_frame, get_label, get_screening_features, transform_to_df
from cv_utils import official_nested_metrics, NestedCVArtifactError

OVERFIT_GAP_THRESHOLD = 0.05         # Gap AUC in-sample − OOF > ngưỡng này -> nghi ngờ overfitting
UNDERFIT_TRAIN_AUC_THRESHOLD = 0.60  # AUC in-sample < ngưỡng này -> nghi ngờ underfitting


def check_duplicate_records(X_full):
    """Kiểm tra trùng lặp bản ghi NGAY TRONG toàn bộ dữ liệu. Khái niệm "chồng
    chéo train/test" của phiên bản trước không còn áp dụng được (không còn
    tập test tách riêng dưới phương pháp 5-Fold CV).

    Lưu ý quan trọng: với dữ liệu y tế có nhiều đặc trưng rời rạc/làm tròn
    (tuổi tính theo năm, BMI làm tròn, huyết áp đo theo bội số 5mmHg...) và
    cỡ mẫu lớn, VIỆC TRÙNG LẶP TỔ HỢP ĐẶC TRƯNG giữa 2 người khác nhau là
    NGẪU NHIÊN VÀ BÌNH THƯỜNG (birthday paradox), khác về bản chất với việc
    thu thập trùng cùng 1 bệnh nhân nhiều lần."""
    n_total = len(X_full)
    n_dup = int(X_full.duplicated().sum())
    pct = n_dup / n_total * 100 if n_total > 0 else 0

    status = "✅ Pass" if pct < 1.0 else ("ℹ️ Cần lưu ý" if pct < 15.0 else "⚠️ Warning")
    return {
        "n_total_rows": int(n_total),
        "approx_cross_duplicate_rows": n_dup,
        "approx_cross_duplicate_pct": round(float(pct), 2),
        "status": status,
        "note": ("Trùng lặp TỔ HỢP ĐẶC TRƯNG trong toàn bộ dữ liệu (khái niệm 'chồng chéo "
                 "train/test' không còn áp dụng dưới phương pháp 5-Fold CV — rò rỉ tiền xử lý được "
                 "chặn bằng thiết kế nhờ fit lại preprocessor trong từng fold). Tỉ lệ cao có thể do "
                 "thu thập trùng bệnh nhân, KHÔNG hẳn là rò rỉ dữ liệu cổ điển nếu số đặc trưng ít/"
                 "rời rạc và cỡ mẫu lớn."),
    }


def diagnose_track(disease, track):
    cfg = DISEASE_CONFIGS[disease]
    suffix = "" if track == "full" else "_screening"

    model_path = os.path.join(MODELS_DIR, f"{disease}{suffix}_best_model.pkl")
    prep_path = os.path.join(MODELS_DIR, f"{disease}{suffix}_preprocessor.pkl")
    meta_path = os.path.join(MODELS_DIR, f"{disease}{suffix}_best_model_metadata.json")
    if not (os.path.exists(model_path) and os.path.exists(prep_path) and os.path.exists(meta_path)):
        return None

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    try:
        official = official_nested_metrics(meta)
    except NestedCVArtifactError as e:
        # FAIL LOUDLY, không silently fallback về Pooled OOF ROC-AUC legacy.
        print(f"  [SKIP {disease}/{track}] {e}")
        return {
            "disease": disease, "track": track, "label_vi": cfg["label_vi"],
            "status": "nested_cv_artifacts_missing", "error": str(e),
        }

    if track == "screening":
        screening = get_screening_features(disease)
        if screening is None:
            return None
        numeric, categorical = screening
    else:
        numeric, categorical = None, None

    model = joblib.load(model_path)
    preprocessor = joblib.load(prep_path)

    raw = load_raw(disease)
    df = clean(disease, raw)
    X = get_feature_frame(disease, df, numeric, categorical)
    y_arr = get_label(disease, df).values

    # --- 1. Trùng lặp bản ghi trong toàn bộ dữ liệu ---
    leakage = check_duplicate_records(X)

    # --- 2 & 3. Overfitting / Underfitting: AUC in-sample vs AUC Nested Outer OOF chính thức ---
    X_t = transform_to_df(preprocessor, X)  # preprocessor đã fit sẵn trên 100% dữ liệu (mô hình cuối)
    auc_in_sample = roc_auc_score(y_arr, model.predict_proba(X_t)[:, 1])
    auc_oof = official["roc_auc"]  # AUC Nested Outer OOF — CHÍNH THỨC (không phải legacy Pooled OOF)

    gap = auc_in_sample - auc_oof
    overfit_flag = gap > OVERFIT_GAP_THRESHOLD
    underfit_flag = auc_in_sample < UNDERFIT_TRAIN_AUC_THRESHOLD

    if underfit_flag:
        verdict = ("⚠️ Underfitting HOẶC dữ liệu không có tín hiệu — cần đối chiếu Label "
                    "Validity Check để phân biệt 2 nguyên nhân này")
    elif overfit_flag:
        verdict = "⚠️ Có dấu hiệu Overfitting (chênh lệch AUC in-sample − Nested Outer OOF > 0.05)"
    else:
        verdict = "✅ Không có dấu hiệu overfitting/underfitting đáng kể"

    return {
        "disease": disease, "track": track, "label_vi": cfg["label_vi"],
        "model": type(model).__name__,
        "source": "nested_cv_outer_oof",
        "auc_train": round(float(auc_in_sample), 4),  # = AUC in-sample (tên giữ để tương thích Dashboard)
        "auc_test": round(float(auc_oof), 4),          # = AUC Nested Outer OOF chính thức
        "gap_train_minus_test": round(float(gap), 4),  # = Gap in-sample − Nested Outer OOF
        "overfit_flag": bool(overfit_flag),
        "underfit_flag": bool(underfit_flag),
        "verdict": verdict,
        "leakage": leakage,
    }


def run_all():
    results = []
    pending = []
    for disease in DISEASE_CONFIGS:
        for track in ["full", "screening"]:
            r = diagnose_track(disease, track)
            if r is None:
                continue
            if r.get("status") == "nested_cv_artifacts_missing":
                pending.append(r)
                print(f"[{disease:22s} | {track:10s}] ⚠️ PENDING — nested CV artifacts not found, "
                      "run training before generating official diagnostics.")
                continue
            results.append(r)
            print(f"[{disease:22s} | {track:10s}] {r['model']:<18s} "
                  f"AUC_in-sample={r['auc_train']:.4f} AUC_OOF={r['auc_test']:.4f} "
                  f"Gap={r['gap_train_minus_test']:+.4f} | {r['verdict']}")
            print(f"    Duplicate check: {r['leakage']['status']} "
                  f"(trùng lặp tổ hợp đặc trưng: {r['leakage']['approx_cross_duplicate_pct']}% "
                  f"= {r['leakage']['approx_cross_duplicate_rows']} dòng)")

    # Đối chiếu với Univariate Leakage Risk Screening đã tính trong Dataset Quality Assessment
    dq_path = os.path.join(REPORTS_DIR, "data_quality_report.json")
    leakage_summary = []
    if os.path.exists(dq_path):
        with open(dq_path, encoding="utf-8") as f:
            dq = json.load(f)
        for disease, report in dq.items():
            lk = next((c for c in report["checks"] if c["check"] == "Univariate Leakage Risk Screening"), None)
            if lk:
                leakage_summary.append({"disease": disease, "status": lk["status"], "detail": lk["detail"]})

    out = {"model_diagnostics": results, "pending_nested_cv_rerun": pending, "leakage_risk_cross_check": leakage_summary}
    with open(os.path.join(REPORTS_DIR, "model_diagnostics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print("\nĐã lưu reports/model_diagnostics.json")
    if pending:
        print(f"⚠️  {len(pending)} track(s) PENDING vì thiếu artifact Nested CV — xem 'pending_nested_cv_rerun'.")
    return out


if __name__ == "__main__":
    run_all()
