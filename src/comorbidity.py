"""
comorbidity.py
==============
Module "Phân tích đồng mắc liên bệnh" - Bổ sung 2 của đề cương (Mục 2.2).

QUAN TRỌNG - phạm vi chính xác của phân tích này (cần nói rõ khi bảo vệ):
Ba bộ dữ liệu là ba cohort ĐỘC LẬP (không có mã bệnh nhân chung), nên KHÔNG
thể ghép nối bệnh nhân thật giữa 3 bệnh. Phân tích đồng mắc ở đây thực hiện
ở hai mức mà dữ liệu cho phép:
  (A) Trong nội bộ 1 bộ dữ liệu, khi bộ đó có sẵn nhãn/đặc trưng của bệnh
      khác (vd. bộ Hypertension có cột 'Diabetes' Yes/No; bộ Diabetes có cột
      'hypertension' và 'heart_disease' 0/1) -> đây là bằng chứng đồng mắc
      THẬT, kiểm định bằng Chi-square.
  (B) Giữa các bộ dữ liệu khác nhau, so sánh PHÂN PHỐI của các đặc trưng dùng
      chung (tuổi, BMI, glucose, huyết áp) theo nhãn bệnh của từng bộ, để trả
      lời câu hỏi "yếu tố nguy cơ X ảnh hưởng thế nào ở cả 3 bệnh" - đây là so
      sánh liên bệnh ở mức QUẦN THỂ, không phải mức cá thể.
"""
import os
import json
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pointbiserialr

from config import DISEASE_CONFIGS, PROCESSED_DIR, REPORTS_DIR

EXCLUDED_COHORTS = {"hypertension_nhanes", "hypertension_nhanes_cdc"}


def load_cleaned(disease):
    return pd.read_csv(os.path.join(PROCESSED_DIR, f"{disease}_full_cleaned.csv"))


def within_dataset_comorbidity():
    """(A) Kiểm định đồng mắc trong nội bộ 1 bộ dữ liệu.

    GHI CHÚ THIẾT KẾ (phát hiện qua code review — không sửa thành vòng lặp
    generic qua config.py): mỗi cặp kiểm định dưới đây gắn với MỘT quan hệ
    lâm sàng cụ thể (vd. "Diabetes tự khai" vs "Hypertension đo được") chỉ
    tồn tại ở đúng 1-2 bộ dữ liệu, đòi hỏi hiểu biết chuyên môn để xác định
    cặp cột nào đáng so sánh — khác với `cross_dataset_shared_features()` ở
    dưới (vốn generic hoá được vì so sánh cùng 1 danh sách đặc trưng dùng
    chung cho MỌI bệnh). Viết tay từng cặp ở đây rõ ràng và dễ kiểm chứng hơn
    một vòng lặp generic giả định cấu trúc cột giống nhau giữa các bệnh
    (vốn không đúng trong trường hợp này)."""
    results = []

    hyp = load_cleaned("hypertension")
    ct = pd.crosstab(hyp["Diabetes"], hyp["Hypertension"])
    chi2, p, dof, _ = chi2_contingency(ct)
    rate_diab_yes = hyp.loc[hyp["Diabetes"] == "Yes", "_label"].mean()
    rate_diab_no = hyp.loc[hyp["Diabetes"] == "No", "_label"].mean()
    results.append({
        "dataset": "hypertension",
        "so_sanh": "Tỉ lệ tăng huyết áp giữa nhóm CÓ và KHÔNG tiểu đường",
        "rate_group_positive": round(float(rate_diab_yes), 4),
        "rate_group_negative": round(float(rate_diab_no), 4),
        "chi2": round(float(chi2), 3),
        "p_value": float(p),
        "significant_0.05": bool(p < 0.05),
    })

    dia = load_cleaned("diabetes")
    ct2 = pd.crosstab(dia["hypertension"], dia["diabetes"])
    chi2b, pb, _, _ = chi2_contingency(ct2)
    rate_hyp_yes = dia.loc[dia["hypertension"] == 1, "_label"].mean()
    rate_hyp_no = dia.loc[dia["hypertension"] == 0, "_label"].mean()
    results.append({
        "dataset": "diabetes",
        "so_sanh": "Tỉ lệ đái tháo đường giữa nhóm CÓ và KHÔNG tăng huyết áp (tự khai)",
        "rate_group_positive": round(float(rate_hyp_yes), 4),
        "rate_group_negative": round(float(rate_hyp_no), 4),
        "chi2": round(float(chi2b), 3),
        "p_value": float(pb),
        "significant_0.05": bool(pb < 0.05),
    })

    ct3 = pd.crosstab(dia["heart_disease"], dia["diabetes"])
    chi2c, pc, _, _ = chi2_contingency(ct3)
    rate_hd_yes = dia.loc[dia["heart_disease"] == 1, "_label"].mean()
    rate_hd_no = dia.loc[dia["heart_disease"] == 0, "_label"].mean()
    results.append({
        "dataset": "diabetes",
        "so_sanh": "Tỉ lệ đái tháo đường giữa nhóm CÓ và KHÔNG bệnh tim (tự khai)",
        "rate_group_positive": round(float(rate_hd_yes), 4),
        "rate_group_negative": round(float(rate_hd_no), 4),
        "chi2": round(float(chi2c), 3),
        "p_value": float(pc),
        "significant_0.05": bool(pc < 0.05),
    })

    # NHANES: bổ sung sau code review — bộ dữ liệu này có cột "Diabetes" tự
    # khai (Yes/No), có thể đối chiếu với nhãn Hypertension ĐO ĐƯỢC (không
    # phải tự khai) theo đúng tiêu chuẩn ACC/AHA 2017 — một phép so sánh
    # "tự khai vs đo được" mà 3 bộ dữ liệu Kaggle không có.
    nhanes = load_cleaned("hypertension_nhanes")
    ct4 = pd.crosstab(nhanes["Diabetes"], nhanes["Hypertension"])
    chi2d, pd_val, _, _ = chi2_contingency(ct4)
    rate_nh_yes = nhanes.loc[nhanes["Diabetes"] == "Yes", "_label"].mean()
    rate_nh_no = nhanes.loc[nhanes["Diabetes"] == "No", "_label"].mean()
    results.append({
        "dataset": "hypertension_nhanes",
        "so_sanh": "Tỉ lệ tăng huyết áp (đo được, ACC/AHA 2017) giữa nhóm CÓ và KHÔNG tiểu đường (tự khai)",
        "rate_group_positive": round(float(rate_nh_yes), 4),
        "rate_group_negative": round(float(rate_nh_no), 4),
        "chi2": round(float(chi2d), 3),
        "p_value": float(pd_val),
        "significant_0.05": bool(pd_val < 0.05),
    })

    return results


def cross_dataset_shared_features():
    """(B) So sánh phân phối đặc trưng dùng chung (tuổi, BMI, glucose) theo
    nhãn bệnh, giữa 3 bộ dữ liệu Kaggle gốc. Loại trừ hypertension_nhanes vì
    lý do tương tự `build_unified_population_table()` ở trên (cohort đối
    chứng bên ngoài, không phải 1 trong 3 bài toán gốc được so sánh ở đây;
    cũng không có cột shared_glucose nên nếu lặp qua sẽ chỉ góp phần age/bmi
    một cách không nhất quán, thiếu hẳn glucose)."""
    rows = []
    for disease in DISEASE_CONFIGS:
        if disease in EXCLUDED_COHORTS:
            continue
        df = load_cleaned(disease)
        for feat in ["shared_age", "shared_bmi", "shared_glucose"]:
            if feat not in df.columns:
                continue
            pos = df.loc[df["_label"] == 1, feat]
            neg = df.loc[df["_label"] == 0, feat]
            r, p = pointbiserialr(df["_label"], df[feat])
            rows.append({
                "disease": disease,
                "feature": feat,
                "mean_positive": round(float(pos.mean()), 2),
                "mean_negative": round(float(neg.mean()), 2),
                "point_biserial_r": round(float(r), 3),
                "p_value": float(p),
            })
    return pd.DataFrame(rows)


def build_unified_population_table():
    """Gộp 3 bộ dữ liệu Kaggle gốc ở mức đặc trưng dùng chung để vẽ biểu đồ so
    sánh 3 bệnh trên cùng 1 trục (age/bmi/glucose), phục vụ Dashboard - Trang
    Comorbidity.

    LƯU Ý: cố ý LOẠI TRỪ hypertension_nhanes — đây là cohort đối chứng bên
    ngoài (Independent Dataset Evaluation, dân số Hoa Kỳ qua khảo sát NHANES) chứ không
    phải 1 trong 3 bài toán y tế gốc mà phân tích đồng mắc này so sánh; đưa
    vào đây sẽ trộn lẫn 2 mục đích khác nhau. NHANES cũng không có cột
    shared_glucose (không khai báo Glucose là đặc trưng dùng chung ở
    config.py), nên nếu lặp qua toàn bộ DISEASE_CONFIGS sẽ tạo ra 100% NaN ở
    cột glucose cho nhóm này — một lỗi từng xảy ra trước khi được phát hiện
    và sửa ở đây."""
    frames = []
    for disease, cfg in DISEASE_CONFIGS.items():
        if disease in EXCLUDED_COHORTS:
            continue
        df = load_cleaned(disease)
        keep = ["shared_age", "shared_bmi", "shared_glucose", "_label"]
        keep = [c for c in keep if c in df.columns]
        sub = df[keep].copy()
        sub["disease"] = cfg["label_vi"]
        frames.append(sub)
    unified = pd.concat(frames, ignore_index=True)
    unified = unified.rename(columns={
        "shared_age": "age", "shared_bmi": "bmi", "shared_glucose": "glucose", "_label": "positive"
    })
    return unified


def run_all():
    within = within_dataset_comorbidity()
    cross = cross_dataset_shared_features()
    unified = build_unified_population_table()

    with open(os.path.join(REPORTS_DIR, "comorbidity_within_dataset.json"), "w", encoding="utf-8") as f:
        json.dump(within, f, ensure_ascii=False, indent=2)
    cross.to_csv(os.path.join(REPORTS_DIR, "comorbidity_cross_dataset.csv"), index=False)
    unified.to_csv(os.path.join(PROCESSED_DIR, "unified_population_shared_features.csv"), index=False)

    print("=== (A) Đồng mắc nội bộ từng bộ dữ liệu ===")
    for r in within:
        print(r)
    print("\n=== (B) So sánh đặc trưng dùng chung giữa 3 bệnh ===")
    print(cross.to_string(index=False))
    return within, cross, unified


if __name__ == "__main__":
    run_all()
