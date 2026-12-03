"""
test_new_ideas.py
==================
Kiểm tra 3 ý tưởng mới: Conformal Prediction, Composite Cardiometabolic Risk
Score, và Actionable Recourse.
"""
import os
import joblib
import numpy as np
import pandas as pd
import pytest

from config import MODELS_DIR, DISEASE_CONFIGS, ACTIONABLE_FEATURES
from data_pipeline import transform_to_df
from advanced_evaluation import conformal_prediction_analysis, conformal_predict_single
from composite_risk import compute_composite_risk, build_composite_input, COMPOSITE_DISEASES
from recourse import compute_recourse, _apply_overrides


# ---------------------------------------------------------------------------
# Conformal Prediction
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("disease", list(DISEASE_CONFIGS.keys()))
def test_conformal_prediction_empirical_coverage_matches_target(disease):
    """Điều kiện lý thuyết cốt lõi của Conformal Prediction: độ phủ thực
    nghiệm phải xấp xỉ đúng mức tin cậy mục tiêu (cho phép sai số nhỏ do cỡ
    mẫu hữu hạn)."""
    import os
    if not os.path.exists(os.path.join(MODELS_DIR, f"{disease}_metrics_comparison.csv")):
        pytest.skip(f"Chưa huấn luyện {disease} trong môi trường test này")
    r = conformal_prediction_analysis(disease, alpha=0.10)
    assert abs(r["empirical_coverage"] - r["target_coverage"]) < 0.03


@pytest.mark.parametrize("disease", list(DISEASE_CONFIGS.keys()))
def test_conformal_prediction_empty_set_only_when_qhat_below_half(disease):
    """Tập dự đoán RỖNG {} chỉ có thể xảy ra khi q_hat < 0,5 (Sadinle et al.
    2019) — đây là tính chất toán học đã biết của phương pháp, không phải
    lỗi cài đặt. Nếu q_hat >= 0,5 thì n_empty PHẢI bằng 0."""
    import os
    if not os.path.exists(os.path.join(MODELS_DIR, f"{disease}_metrics_comparison.csv")):
        pytest.skip(f"Chưa huấn luyện {disease} trong môi trường test này")
    r = conformal_prediction_analysis(disease, alpha=0.10)
    if r["q_hat"] >= 0.5:
        assert r["n_empty"] == 0
    # Nếu q_hat < 0.5, n_empty >= 0 đều hợp lệ (không assert cụ thể một số nào)


def test_conformal_predict_single_returns_valid_status():
    for prob in [0.05, 0.5, 0.95]:
        status, q_hat = conformal_predict_single("diabetes", prob, alpha=0.10)
        assert status in ("positive", "negative", "uncertain", "empty")
        assert 0 <= q_hat <= 1


def test_conformal_predict_single_detects_empty_zone_for_diabetes():
    """Diabetes có q_hat ≈ 0,4733 < 0,5 (mô hình phân biệt rất tốt, AUC cao)
    — xác suất 0,50 (chính giữa) phải rơi vào vùng tập RỖNG theo đúng công
    thức toán học (Sadinle et al. 2019), không phải 'uncertain' thông
    thường."""
    r = conformal_prediction_analysis("diabetes", alpha=0.10)
    assert r["q_hat"] < 0.5  # điều kiện tiên quyết để hiện tượng này xảy ra
    status, _ = conformal_predict_single("diabetes", 0.50, alpha=0.10, q_hat=r["q_hat"])
    assert status == "empty"


# ---------------------------------------------------------------------------
# Composite Cardiometabolic Risk Score
# ---------------------------------------------------------------------------
def _sample_profile(**overrides):
    profile = {
        "age": 45, "gender": "Nam", "height_cm": 170, "weight_kg": 75,
        "systolic_bp": 125, "diastolic_bp": 82, "smoker": False, "alcohol": False,
        "physically_active": True, "sleep_hours": 7.0, "sleep_trouble": False,
        "self_report_hypertension": False, "self_report_diabetes": False,
        "self_report_heart_disease": False, "race": "Other", "pulse": 72,
    }
    profile.update(overrides)
    return profile


def test_composite_risk_returns_all_three_diseases():
    r = compute_composite_risk(_sample_profile())
    assert set(r["probabilities"].keys()) == set(COMPOSITE_DISEASES)
    for p in r["probabilities"].values():
        assert 0.0 <= p <= 1.0


def test_composite_risk_high_risk_profile_flags_higher_than_low_risk():
    high = compute_composite_risk(_sample_profile(
        age=60, weight_kg=100, systolic_bp=150, diastolic_bp=98, smoker=True,
        alcohol=True, physically_active=False, sleep_hours=5.0,
    ))
    low = compute_composite_risk(_sample_profile(
        age=25, weight_kg=60, systolic_bp=110, diastolic_bp=70,
    ))
    assert high["n_high"] >= low["n_high"]
    assert sum(high["probabilities"].values()) > sum(low["probabilities"].values())


def test_composite_risk_bmi_computed_correctly():
    profile = _sample_profile(height_cm=170, weight_kg=72.25)
    r = compute_composite_risk(profile)
    expected_bmi = 72.25 / (1.70 ** 2)
    assert abs(r["bmi"] - expected_bmi) < 0.01


def test_build_composite_input_maps_gender_consistently():
    inputs, _ = build_composite_input(_sample_profile(gender="Nam"))
    assert inputs["cardio"]["gender"] == 2
    assert inputs["diabetes"]["gender"] == "Male"
    assert inputs["hypertension_nhanes"]["Gender"] == "male"

    inputs_f, _ = build_composite_input(_sample_profile(gender="Nữ"))
    assert inputs_f["cardio"]["gender"] == 1
    assert inputs_f["diabetes"]["gender"] == "Female"
    assert inputs_f["hypertension_nhanes"]["Gender"] == "female"


# ---------------------------------------------------------------------------
# Actionable Recourse
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("disease", list(ACTIONABLE_FEATURES.keys()))
def test_recourse_low_risk_needs_no_action(disease):
    import os
    model_path = os.path.join(MODELS_DIR, f"{disease}_best_model.pkl")
    if not os.path.exists(model_path):
        pytest.skip(f"Chưa huấn luyện {disease} trong môi trường test này")
    model = joblib.load(model_path)
    preprocessor = joblib.load(os.path.join(MODELS_DIR, f"{disease}_preprocessor.pkl"))
    r = compute_recourse(disease, model, preprocessor, pd.DataFrame([{}]), current_prob=0.10)
    assert r["target_prob"] is None
    assert "message" in r


def test_recourse_returns_none_for_hypertension_kaggle():
    """hypertension (Kaggle) KHÔNG có trong ACTIONABLE_FEATURES — mô hình
    không có tín hiệu thật nên recourse không có ý nghĩa lâm sàng (mục đích:
    tránh đưa ra đề xuất giả tạo từ một mô hình học nhiễu ngẫu nhiên)."""
    assert "hypertension" not in ACTIONABLE_FEATURES


def test_recourse_cardio_high_risk_produces_options():
    model = joblib.load(os.path.join(MODELS_DIR, "cardio_best_model.pkl"))
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "cardio_preprocessor.pkl"))
    row = pd.DataFrame([{
        "age_years": 55, "height": 170, "weight": 92, "ap_hi": 150, "ap_lo": 95,
        "bmi": 92 / (1.70 ** 2), "gender": 2, "cholesterol": 3, "gluc": 2,
        "smoke": 1, "alco": 1, "active": 0,
    }])
    Xt = transform_to_df(preprocessor, row)
    prob = model.predict_proba(Xt)[0, 1]
    r = compute_recourse("cardio", model, preprocessor, row, prob, feature_labels={"bmi": "BMI"})
    assert r["target_prob"] is not None
    assert len(r["numeric_options"]) > 0 or len(r["categorical_options"]) > 0
    # Mọi lựa chọn categorical đề xuất phải khác giá trị hiện tại
    for opt in r["categorical_options"]:
        assert opt["current"] != opt["suggested"]


def test_recourse_cardio_weight_override_recomputes_bmi():
    row = pd.DataFrame([{
        "age_years": 55, "height": 170, "weight": 92, "ap_hi": 150, "ap_lo": 95,
        "bmi": 92 / (1.70 ** 2), "gender": 2, "cholesterol": 3, "gluc": 2,
        "smoke": 1, "alco": 1, "active": 0,
    }])
    updated = _apply_overrides(row, "cardio", {"weight": 85})
    expected = 85 / (1.70 ** 2)
    assert abs(float(updated["weight"].iloc[0]) - 85.0) < 1e-9
    assert abs(float(updated["bmi"].iloc[0]) - expected) < 1e-9


def test_recourse_cardio_never_returns_inconsistent_weight_bmi_pair():
    model = joblib.load(os.path.join(MODELS_DIR, "cardio_best_model.pkl"))
    preprocessor = joblib.load(os.path.join(MODELS_DIR, "cardio_preprocessor.pkl"))
    row = pd.DataFrame([{
        "age_years": 55, "height": 170, "weight": 92, "ap_hi": 150, "ap_lo": 95,
        "bmi": 92 / (1.70 ** 2), "gender": 2, "cholesterol": 3, "gluc": 2,
        "smoke": 1, "alco": 1, "active": 0,
    }])
    Xt = transform_to_df(preprocessor, row)
    prob = model.predict_proba(Xt)[0, 1]
    r = compute_recourse("cardio", model, preprocessor, row, prob)
    for opt in r["numeric_options"]:
        if opt["feature"] == "weight" and opt["reachable"]:
            expected_bmi = opt["target"] / (1.70 ** 2)
            overridden = _apply_overrides(row, "cardio", {"weight": opt["target"]})
            assert abs(float(overridden["bmi"].iloc[0]) - expected_bmi) < 1e-9
