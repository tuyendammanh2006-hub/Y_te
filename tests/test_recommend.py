"""
test_recommend.py
==================
Kiểm tra Recommendation Engine không crash với bất kỳ bệnh nào và luôn kèm
cảnh báo "không thay thế chẩn đoán bác sĩ" — đây là yêu cầu đạo đức đã cam
kết trong đề cương (mục 9 — Rủi ro và phương án xử lý), nên cần test tự
động để không bị thiếu sót khi thêm bệnh mới.
"""
import pytest

from config import DISEASE_CONFIGS as DC
from recommend import get_recommendations, risk_level


SAMPLE_INPUTS = {
    "hypertension": {"BMI": 27, "Salt_Intake": 6, "Smoking_Status": "Never", "Stress_Level": 5, "Sleep_Duration": 7, "Systolic_BP": 120},
    "cardio": {"cholesterol": 1, "gluc": 1, "active": 1, "smoke": 0, "ap_hi": 120},
    "diabetes": {"HbA1c_level": 5.5, "blood_glucose_level": 100, "bmi": 24, "smoking_history": "never"},
    "hypertension_nhanes": {"BMI": 25, "TotChol": 4.5, "Smoke100n": "Non-Smoker", "PhysActive": "Yes", "SleepHrsNight": 7},
}


@pytest.mark.parametrize("disease", list(DC.keys()))
@pytest.mark.parametrize("prob", [0.1, 0.5, 0.9])
def test_get_recommendations_does_not_crash(disease, prob):
    inputs = SAMPLE_INPUTS.get(disease, {})
    recs = get_recommendations(disease, inputs, prob)
    assert isinstance(recs, list) and len(recs) > 0, f"[{disease}] get_recommendations() phải trả về danh sách không rỗng"


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_recommendations_include_disclaimer(disease):
    inputs = SAMPLE_INPUTS.get(disease, {})
    recs = get_recommendations(disease, inputs, 0.7)
    full_text = " ".join(recs).lower()
    assert "không thay thế" in full_text or "tham khảo" in full_text, \
        f"[{disease}] khuyến nghị phải kèm cảnh báo không thay thế chẩn đoán bác sĩ"


@pytest.mark.parametrize("prob,expected", [(0.1, "Thấp"), (0.5, "Trung bình"), (0.9, "Cao")])
def test_risk_level_thresholds(prob, expected):
    level, _ = risk_level(prob)
    assert level == expected, f"prob={prob} kỳ vọng mức '{expected}', nhận được '{level}'"


def test_track_a_screening_no_lab_based_claims():
    """Khoá lại bug NGHIÊM TRỌNG đã phát hiện qua code review: khuyến nghị
    Cardio từng khẳng định 'cholesterol cao' chỉ vì xác suất dự đoán cao
    (prob>=0.7), kể cả khi KHÔNG CÓ dữ liệu cholesterol trong input (đúng
    tình huống Track A — Sàng lọc). Test này mô phỏng input Track A (thiếu
    hoàn toàn key 'cholesterol'/'gluc') với prob cao và khẳng định KHÔNG có
    tuyên bố cholesterol/glucose nào xuất hiện."""
    track_a_input_cardio = {"active": 1, "smoke": 0, "ap_hi": 120}  # không có "cholesterol"/"gluc"
    recs = get_recommendations("cardio", track_a_input_cardio, prob=0.95)  # prob rất cao
    full_text = " ".join(recs).lower()
    assert "cholesterol ở mức cao" not in full_text, \
        "KHÔNG được khẳng định cholesterol cao khi input không có dữ liệu cholesterol (Track A)"
    assert "đường huyết cao hơn bình thường" not in full_text, \
        "KHÔNG được khẳng định glucose cao khi input không có dữ liệu glucose (Track A)"

    track_a_input_diabetes = {"bmi": 24, "smoking_history": "never"}  # không có HbA1c_level/blood_glucose_level
    recs2 = get_recommendations("diabetes", track_a_input_diabetes, prob=0.95)
    full_text2 = " ".join(recs2).lower()
    assert "ngưỡng chẩn đoán đái tháo đường" not in full_text2, \
        "KHÔNG được khẳng định HbA1c ở ngưỡng chẩn đoán khi input không có dữ liệu HbA1c (Track A)"
