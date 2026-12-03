"""
recourse.py
===========
Ý TƯỞNG MỚI — Actionable Recourse (Counterfactual Explanation, dựa trên
Wachter, Mittelstadt & Russell, 2017, *"Counterfactual Explanations without
Opening the Black Box"*): thay vì Recommendation Engine rule-based cố định
(hạn chế đã tự ghi nhận trong báo cáo — `recommend.py`), tính đề xuất DỰA
TRÊN CHÍNH MÔ HÌNH ĐÃ HUẤN LUYỆN — "cần thay đổi CHÍNH XÁC bao nhiêu ở đặc
trưng nào để xác suất dự đoán giảm xuống mức nguy cơ thấp hơn?".

Khác biệt cốt lõi so với What-if Analysis (đã có trên Dashboard): What-if để
người dùng TỰ kéo 1 thanh trượt và quan sát; Recourse TỰ ĐỘNG TÌM NGƯỢC ra
giá trị cần đạt để vượt qua ngưỡng mức nguy cơ, cho TỪNG đặc trưng có thể
thay đổi được, và xếp hạng theo mức thay đổi cần thiết — biến một công cụ
khám phá thành một đề xuất hành động cụ thể.

Giới hạn phạm vi CÓ CHỦ ĐÍCH (xem ACTIONABLE_FEATURES ở config.py): chỉ tính
recourse trên các đặc trưng lối sống thật sự thay đổi được qua hành vi (BMI,
hút thuốc, vận động, giấc ngủ, rượu bia) — KHÔNG tính trên tuổi/giới tính
(không đổi được) hay chỉ số xét nghiệm/sinh hiệu (glucose, HbA1c, huyết áp,
cholesterol — đây là KẾT QUẢ của bệnh, không phải đòn bẩy hành vi; đề xuất
"hãy giảm glucose máu" là vô nghĩa/lặp vòng).
"""
import numpy as np
EVIDENCE_LIMITS = (
    "Đây là gợi ý COUNTERFACTUAL theo mô hình (thay đổi đầu vào nào làm xác suất DỰ ĐOÁN của mô hình thấp hơn), KHÔNG phải bằng chứng rằng thay đổi đó làm giảm nguy cơ mắc bệnh thật. Giới hạn: (1) tính khả thi (feasibility) chỉ theo khoảng giá trị khai báo; (2) bỏ qua phụ thuộc giữa các đặc trưng (đổi BMI kéo theo huyết áp, chuyển hoá...); (3) tính khả thi hành động (actionability) và độ ổn định (stability) của đề xuất khi dữ liệu/mô hình đổi chưa được kiểm chứng; (4) quan hệ liên hệ, không phải nhân quả. Cần tư vấn của nhân viên y tế."
)

import pandas as pd

from config import ACTIONABLE_FEATURES
from data_pipeline import transform_to_df

N_SEARCH_STEPS = 60  # số điểm dò trong khoảng giá trị hợp lý của mỗi đặc trưng số


def _target_threshold(current_prob):
    """Ngưỡng mục tiêu: giảm xuống MỘT mức nguy cơ thấp hơn (không nhất
    thiết về 0). Cao (≥0,70) -> Trung bình (<0,70); Trung bình (≥0,35) ->
    Thấp (<0,35); đã Thấp -> không cần recourse."""
    if current_prob >= 0.70:
        return 0.6999, "Trung bình"
    elif current_prob >= 0.35:
        return 0.3499, "Thấp"
    return None, None


def _apply_overrides(row_df, disease, overrides):
    """Áp dụng counterfactual nhưng giữ các quan hệ biến dẫn xuất nhất quán."""
    row = row_df.copy()
    for k, v in overrides.items():
        row[k] = v
    if disease == "cardio" and "weight" in overrides:
        if "height" not in row.columns or "height" not in row_df.columns:
            raise ValueError("Cardio recourse cần height để tính lại BMI từ weight.")
        height_cm = float(row["height"].iloc[0])
        if height_cm <= 0:
            raise ValueError("Height phải dương để tính BMI.")
        row["bmi"] = float(row["weight"].iloc[0]) / ((height_cm / 100.0) ** 2)
    return row


def _predict_with_override(model, preprocessor, row_df, overrides, disease=None):
    row = _apply_overrides(row_df, disease, overrides)
    Xt = transform_to_df(preprocessor, row)
    return float(model.predict_proba(Xt)[0, 1])


def compute_recourse(disease, model, preprocessor, row_df, current_prob, feature_labels=None):
    """Trả về dict:
      target_prob, target_level: ngưỡng và mức cần đạt (None nếu đã Thấp)
      numeric_options: list [{feature, current, target, delta, reachable}]
                        — sắp xếp theo |delta| tương đối tăng dần (dễ nhất trước)
      categorical_options: list [{feature, current, suggested, resulting_prob}]
      combined: {} hoặc None — kết hợp TẤT CẢ đòn bẩy categorical có hại +
                1 đòn bẩy numeric cần thiết còn lại (nếu categorical chưa đủ)
    """
    cfg = ACTIONABLE_FEATURES.get(disease)
    if cfg is None:
        return None

    target_prob, target_level = _target_threshold(current_prob)
    if target_prob is None:
        return {"target_prob": None, "target_level": None, "numeric_options": [],
                "categorical_options": [], "combined": None,
                "message": "Đã ở mức nguy cơ Thấp — không cần đề xuất recourse."}

    feature_labels = feature_labels or {}
    numeric_options = []
    for feat, (lo, hi) in cfg["numeric"].items():
        if feat not in row_df.columns:
            continue
        current_val = float(row_df[feat].values[0])
        # Dò tuyến tính theo hướng CÓ THỂ giảm nguy cơ (thử cả 2 hướng, chọn
        # hướng nào thực sự làm giảm xác suất tại điểm hiện tại)
        probe_lo = _predict_with_override(model, preprocessor, row_df, {feat: max(lo, current_val - 1)}, disease=disease)
        probe_hi = _predict_with_override(model, preprocessor, row_df, {feat: min(hi, current_val + 1)}, disease=disease)
        direction = -1 if probe_lo < probe_hi else 1  # -1: giảm giá trị giúp giảm nguy cơ

        search_range = np.linspace(current_val, lo if direction < 0 else hi, N_SEARCH_STEPS)
        reached_val, reached = None, False
        for v in search_range:
            p = _predict_with_override(model, preprocessor, row_df, {feat: v}, disease=disease)
            if p <= target_prob:
                reached_val, reached = float(v), True
                break
        label = feature_labels.get(feat, feat)
        numeric_options.append({
            "feature": feat, "label": label, "current": current_val,
            "target": reached_val, "delta": (reached_val - current_val) if reached else None,
            "reachable": reached,
        })

    # Sắp xếp: khả thi trước, trong số khả thi thì delta tương đối nhỏ nhất trước
    def _sort_key(o):
        if not o["reachable"]:
            return (1, 0)
        rel = abs(o["delta"]) / max(abs(o["current"]), 1e-6)
        return (0, rel)
    numeric_options.sort(key=_sort_key)

    categorical_options = []
    harmful_overrides = {}
    for feat, (harmful_val, helpful_val) in cfg["categorical_binary"].items():
        if feat not in row_df.columns:
            continue
        current_val = row_df[feat].values[0]
        if str(current_val) != str(harmful_val):
            continue  # đã ở giá trị có lợi rồi, không cần đề xuất
        new_prob = _predict_with_override(model, preprocessor, row_df, {feat: helpful_val}, disease=disease)
        label = feature_labels.get(feat, feat)
        categorical_options.append({
            "feature": feat, "label": label, "current": harmful_val,
            "suggested": helpful_val, "resulting_prob": new_prob,
        })
        harmful_overrides[feat] = helpful_val

    combined = None
    if harmful_overrides:
        combined_prob = _predict_with_override(model, preprocessor, row_df, harmful_overrides, disease=disease)
        combined = {
            "changes": harmful_overrides, "resulting_prob": combined_prob,
            "reaches_target": combined_prob <= target_prob,
        }
        if not combined["reaches_target"] and numeric_options and numeric_options[0]["reachable"]:
            # Kết hợp thêm đòn bẩy số dễ nhất, dò lại với overrides categorical đã áp dụng
            feat0 = numeric_options[0]["feature"]
            lo, hi = cfg["numeric"][feat0]
            current_val = float(row_df[feat0].values[0])
            probe_lo = _predict_with_override(model, preprocessor, row_df, {**harmful_overrides, feat0: max(lo, current_val - 1)}, disease=disease)
            probe_hi = _predict_with_override(model, preprocessor, row_df, {**harmful_overrides, feat0: min(hi, current_val + 1)}, disease=disease)
            direction = -1 if probe_lo < probe_hi else 1
            search_range = np.linspace(current_val, lo if direction < 0 else hi, N_SEARCH_STEPS)
            for v in search_range:
                overrides = {**harmful_overrides, feat0: v}
                p = _predict_with_override(model, preprocessor, row_df, overrides, disease=disease)
                if p <= target_prob:
                    combined["changes"][feat0] = float(v)
                    combined["resulting_prob"] = p
                    combined["reaches_target"] = True
                    break

    return {
        "target_prob": target_prob, "target_level": target_level,
        "numeric_options": numeric_options, "categorical_options": categorical_options,
        "combined": combined,
    }
