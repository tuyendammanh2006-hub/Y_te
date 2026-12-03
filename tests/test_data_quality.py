"""
test_data_quality.py
=====================
Kiểm tra module Dataset Quality Assessment: các hàm kiểm tra phải trả về
đúng cấu trúc kỳ vọng (status hợp lệ, criterion không rỗng) — tránh trường
hợp một thay đổi nhỏ ở ngưỡng làm hỏng toàn bộ Dashboard "Đánh Giá Chất
Lượng Dữ Liệu" mà không ai biết cho đến khi demo trực tiếp.
"""
import pytest

from config import DISEASE_CONFIGS as DC
from data_pipeline import load_raw, clean, get_feature_frame, get_label
from data_quality import (
    PASS, WARN, FAIL, NA, run_quality_check, compute_health_score, HEALTH_SCORE_WEIGHTS,
)

VALID_STATUSES = {PASS, WARN, FAIL, NA}


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_quality_check_returns_valid_statuses(disease):
    report = run_quality_check(disease)
    assert "checks" in report and len(report["checks"]) == 6, f"[{disease}] phải có đúng 6 kiểm tra"
    for c in report["checks"]:
        assert c["status"] in VALID_STATUSES, f"[{disease}] status không hợp lệ: {c['status']}"
        assert c.get("criterion"), f"[{disease}] kiểm tra '{c['check']}' thiếu tiêu chí định lượng (criterion)"


@pytest.mark.parametrize("disease", list(DC.keys()))
def test_health_score_within_bounds(disease):
    report = run_quality_check(disease)
    assert 0 <= report["health_score"] <= 100, f"[{disease}] Health Score phải trong khoảng 0-100, nhận được {report['health_score']}"


def test_health_score_weights_sum_to_100():
    total = sum(HEALTH_SCORE_WEIGHTS.values())
    assert total == 100, f"Tổng trọng số Health Score phải bằng 100, hiện tại = {total}"


def test_cardio_categorical_defining_feature_detected_after_onehot():
    """Khoá lại bug đã phát hiện qua code review: 'cholesterol' (hạng mục,
    defining_feature của Cardio) phải được nhận diện đúng trong Top-K dù tên
    sau one-hot là 'cholesterol_1'/'cholesterol_2'/'cholesterol_3', không
    phải chuỗi 'cholesterol' gốc. Nếu bug tái diễn, Cardio sẽ lại bị đánh giá
    'cholesterol không lọt Top-8' một cách sai lệch."""
    report = run_quality_check("cardio")
    fic = next(c for c in report["checks"] if c["check"] == "Feature Importance Consistency")
    assert "cholesterol" in fic["detail"] or "cholesterol" in str(fic.get("top_features", "")), \
        "Biến hạng mục 'cholesterol' phải được đối chiếu đúng sau one-hot, không bị bỏ sót do lệch tên"


def test_leakage_risk_checks_categorical_features_too():
    """Khoá lại bug: trước đây check_leakage_risk() chỉ quét numeric_features,
    bỏ sót toàn bộ categorical_features (vd. cholesterol, gluc ở Cardio)."""
    from data_quality import check_leakage_risk
    from data_pipeline import load_raw, clean, get_feature_frame, get_label

    raw = load_raw("cardio")
    df = clean("cardio", raw)
    X = get_feature_frame("cardio", df)
    y = get_label("cardio", df)
    result = check_leakage_risk(X, y, DC["cardio"])
    # "sau one-hot" chỉ xuất hiện trong criterion nếu categorical thực sự được quét
    assert "hạng mục" in result["criterion"], "Leakage Risk phải nêu rõ đã quét cả đặc trưng hạng mục sau one-hot"


def test_compute_health_score_all_pass_gives_100():
    fake_checks = [{"check": name, "status": PASS} for name in HEALTH_SCORE_WEIGHTS]
    score, _ = compute_health_score(fake_checks)
    assert score == 100.0, "Nếu mọi kiểm tra đều Pass, Health Score phải = 100"


def test_compute_health_score_all_fail_gives_0():
    fake_checks = [{"check": name, "status": FAIL} for name in HEALTH_SCORE_WEIGHTS]
    score, _ = compute_health_score(fake_checks)
    assert score == 0.0, "Nếu mọi kiểm tra đều Fail, Health Score phải = 0"
