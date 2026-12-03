"""
composite_risk.py
==================
Ý TƯỞNG MỚI — Bảng Điều Khiển Nguy Cơ Chuyển Hóa Tổng Hợp (Composite
Metabolic Risk Panel): kết hợp 3 mô hình Track A (Sàng lọc, không xét
nghiệm) của Cardio, Diabetes, và Hypertension (NHANES) thành MỘT bảng nguy
cơ đa bệnh cho MỘT bệnh nhân, từ MỘT bộ input duy nhất (chỉ cần chỉ số
không xâm lấn: tuổi, BMI, huyết áp đo bằng máy, lối sống) — không cần xét
nghiệm máu cho cả 3 bệnh.

QUAN TRỌNG VỀ PHƯƠNG PHÁP LUẬN: đây KHÔNG phải một mô hình đa đầu ra
(multi-output) được huấn luyện chung trên dữ liệu có liên kết bệnh nhân —
Cardio, Diabetes là 2 cohort Kaggle độc lập, NHANES là cohort thứ 3 hoàn
toàn khác (đã nêu rõ ở Chương 6 báo cáo: "Ba bộ dữ liệu là 3 cohort độc
lập"). Composite Risk Indicator ở đây là kết hợp CÓ Ý THỨC 3 xác suất đầu ra từ 3 mô
hình ĐỘC LẬP, áp dụng cho CÙNG MỘT bệnh nhân thật đang dùng Dashboard —
KHÔNG trộn dữ liệu của 3 cohort khác nhau, nên không vi phạm giả định gì.
Xác suất "có ít nhất 1 trong 3 bệnh" dùng giả định độc lập có điều kiện đơn
giản hoá (nêu rõ trong kết quả), không phải suy luận từ 1 mô hình đa biến
thật.

Cơ sở lâm sàng cho việc kết hợp: `within_dataset_comorbidity()`
(comorbidity.py) đã xác nhận Tăng huyết áp và Đái tháo đường đồng mắc có ý
nghĩa thống kê cao trên chính dữ liệu NHANES-derived (χ²=59,49, p≈0) — không đồng nghĩa với chẩn đoán hội chứng chuyển hóa lâm sàng. Composite
Score này là bước ứng dụng hoá cụ thể phát hiện đó, không phải suy diễn
thêm.
"""
import os
import numpy as np
EVIDENCE_LIMITS = (
    "Xác suất kết hợp P(A hoặc B hoặc C) = 1 − (1−P(A))(1−P(B))(1−P(C)) GIẢ ĐỊNH 3 bệnh độc lập có điều kiện, trong khi dữ liệu chính dự án ghi nhận đồng mắc có ý nghĩa thống kê; 3 mô hình đến từ 3 cohort khác nhau. Đây là chỉ số minh hoạ, KHÔNG phải xác suất lâm sàng chính xác; chưa được kiểm chứng sự phụ thuộc giữa các bệnh. Nếu các bệnh dương tương quan, xác suất 'ít nhất một bệnh' thực tế THẤP hơn công thức độc lập."
)

import pandas as pd
import joblib

from config import MODELS_DIR
from data_pipeline import transform_to_df
from recommend import risk_level

COMPOSITE_DISEASES = ["cardio", "diabetes", "hypertension_nhanes"]
COMPOSITE_LABELS_VI = {
    "cardio": "Bệnh tim mạch", "diabetes": "Đái tháo đường",
    "hypertension_nhanes": "Tăng huyết áp",
}


def load_screening_assets(disease):
    model = joblib.load(os.path.join(MODELS_DIR, f"{disease}_screening_best_model.pkl"))
    preprocessor = joblib.load(os.path.join(MODELS_DIR, f"{disease}_screening_preprocessor.pkl"))
    return model, preprocessor


def build_composite_input(profile):
    """profile: dict theo các trường CHUNG, dễ nhập trên Dashboard ->
    trả về (dict 3 input riêng cho từng mô hình Track A, bmi đã tính)."""
    bmi = profile["weight_kg"] / ((profile["height_cm"] / 100) ** 2)
    is_male = profile["gender"] == "Nam"

    cardio_input = {
        "age_years": profile["age"], "height": profile["height_cm"], "weight": profile["weight_kg"],
        "ap_hi": profile["systolic_bp"], "ap_lo": profile["diastolic_bp"], "bmi": bmi,
        "gender": 2 if is_male else 1,
        "smoke": int(profile["smoker"]), "alco": int(profile["alcohol"]), "active": int(profile["physically_active"]),
    }
    diabetes_input = {
        "age": profile["age"], "bmi": bmi,
        "gender": "Male" if is_male else "Female",
        "smoking_history": "current" if profile["smoker"] else "never",
        "hypertension": int(profile["self_report_hypertension"]),
        "heart_disease": int(profile["self_report_heart_disease"]),
    }
    nhanes_input = {
        "Age": profile["age"], "BMI": bmi,
        "Gender": "male" if is_male else "female",
        "Pulse": profile.get("pulse", 72.0),
        "SleepHrsNight": profile["sleep_hours"],
        "Diabetes": "Yes" if profile["self_report_diabetes"] else "No",
        "Smoke100n": "Smoker" if profile["smoker"] else "Non-Smoker",
        "PhysActive": "Yes" if profile["physically_active"] else "No",
        "SleepTrouble": "Yes" if profile["sleep_trouble"] else "No",
        "Race1": profile.get("race", "Other"),
    }
    return {"cardio": cardio_input, "diabetes": diabetes_input, "hypertension_nhanes": nhanes_input}, bmi


def compute_composite_risk(profile):
    inputs, bmi = build_composite_input(profile)
    probs, per_disease_inputs = {}, {}
    for disease in COMPOSITE_DISEASES:
        model, preprocessor = load_screening_assets(disease)
        row_df = pd.DataFrame([inputs[disease]])
        Xt = transform_to_df(preprocessor, row_df)
        probs[disease] = float(model.predict_proba(Xt)[0, 1])
        per_disease_inputs[disease] = inputs[disease]

    levels = {d: risk_level(p)[0] for d, p in probs.items()}
    n_high = sum(1 for l in levels.values() if l == "Cao")
    n_medium = sum(1 for l in levels.values() if l == "Trung bình")

    # Giả định độc lập có điều kiện — CHỈ để minh hoạ, không phải kết quả mô hình thật
    p_at_least_one = 1 - float(np.prod([1 - p for p in probs.values()]))

    if n_high >= 2:
        composite_flag = "🔴 Nguy cơ Chỉ báo nguy cơ tim–chuyển hóa CAO — nên tầm soát tổng thể sớm"
    elif n_high == 1 or n_medium >= 2:
        composite_flag = "🟡 Nguy cơ Chỉ báo nguy cơ tim–chuyển hóa TRUNG BÌNH — nên theo dõi định kỳ"
    else:
        composite_flag = "🟢 Nguy cơ Chỉ báo nguy cơ tim–chuyển hóa THẤP"

    return {
        "bmi": bmi, "probabilities": probs, "levels": levels,
        "n_high": n_high, "n_medium": n_medium,
        "p_at_least_one_independence_assumed": p_at_least_one,
        "composite_flag": composite_flag,
        "per_disease_inputs": per_disease_inputs,
    }
