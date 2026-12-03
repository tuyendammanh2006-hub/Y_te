"""
test_patient_report_and_model_card.py
=======================================
Kiểm tra 2 module mới: sinh Patient Report PDF và Model Card.
"""
import os
import json
import pytest

from config import DISEASE_CONFIGS, REPORTS_DIR
from patient_report import generate_patient_report_pdf


def test_generate_patient_report_pdf_basic():
    pdf_bytes = generate_patient_report_pdf(
        disease_label="Bệnh tim mạch", model_name="CatBoost", prob=0.65,
        risk_level_str="Trung bình",
        input_data={"age_years": 50, "bmi": 27.0},
        feature_labels={"age_years": "Tuổi", "bmi": "BMI"},
        shap_top=[("age_years", 0.1, 50), ("bmi", -0.02, 27.0)],
        recommendations=["Mức độ rủi ro: Trung bình", "Nên tái khám định kỳ."],
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes[:4] == b"%PDF"  # magic bytes chuẩn của file PDF
    assert len(pdf_bytes) > 1000


def test_generate_patient_report_pdf_vietnamese_diacritics():
    """Đảm bảo không crash với text tiếng Việt có đầy đủ dấu (kiểm tra gián
    tiếp: font DejaVu phải được đăng ký đúng, nếu không sẽ lỗi ngay khi build)."""
    pdf_bytes = generate_patient_report_pdf(
        disease_label="Tăng huyết áp", model_name="LightGBM", prob=0.3,
        risk_level_str="Thấp",
        input_data={"Tuổi": 45, "Cholesterol": "Bình thường"},
        feature_labels={},
        shap_top=[],
        recommendations=["Duy trì lối sống lành mạnh, hạn chế muối và rượu bia."],
    )
    assert pdf_bytes[:4] == b"%PDF"


def test_generate_patient_report_pdf_no_shap_no_recommendations():
    """Không được crash khi shap_top/recommendations rỗng (trường hợp biên)."""
    pdf_bytes = generate_patient_report_pdf(
        disease_label="Đái tháo đường", model_name="CatBoost", prob=0.1,
        risk_level_str="Thấp", input_data={"age": 30},
        feature_labels={}, shap_top=[], recommendations=[],
    )
    assert pdf_bytes[:4] == b"%PDF"


@pytest.mark.parametrize("disease", list(DISEASE_CONFIGS.keys()))
def test_model_card_files_exist_and_valid(disease):
    json_path = os.path.join(REPORTS_DIR, "model_cards", f"{disease}_model_card.json")
    md_path = os.path.join(REPORTS_DIR, "model_cards", f"{disease}_model_card.md")
    if not os.path.exists(json_path):
        pytest.skip(f"Chưa sinh model card cho {disease} trong môi trường test này")

    with open(json_path, encoding="utf-8") as f:
        card = json.load(f)
    assert "performance" in card
    assert "roc_auc_oof" in card["performance"]
    assert "fairness" in card
    assert "intended_use" in card
    assert "out_of_scope_use" in card

    assert os.path.exists(md_path)
    with open(md_path, encoding="utf-8") as f:
        md_content = f.read()
    assert "Model Card" in md_content
    assert len(md_content) > 200
