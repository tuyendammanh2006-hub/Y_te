"""
test_advanced_evaluation.py
============================
Khoá lại bug đã phát hiện qua code review: Ablation Study baseline
(`_select_baseline_numeric_features`) trước đây lấy đơn giản
`numeric_features[:3]`, vô tình chọn phải đặc trưng cần xét nghiệm máu ở
Diabetes (HbA1c_level) và Hypertension-NHANES (TotChol) — mâu thuẫn với
thông điệp "sàng lọc không cần xét nghiệm" ở Chương 7 báo cáo.
"""
from config import DISEASE_CONFIGS as DC
from advanced_evaluation import _select_baseline_numeric_features


def test_baseline_avoids_lab_features_when_possible():
    for disease, cfg in DC.items():
        lab = set(cfg.get("lab_features", []))
        if not lab:
            continue
        baseline = _select_baseline_numeric_features(cfg)
        non_lab_available = [f for f in cfg["numeric_features"] if f not in lab]
        if len(non_lab_available) >= 3:
            # Nếu đủ đặc trưng phi xét nghiệm, baseline KHÔNG được chứa lab_features
            overlap = set(baseline) & lab
            assert not overlap, f"[{disease}] baseline vô tình chứa lab_features: {overlap}"


def test_baseline_hypertension_nhanes_excludes_totchol():
    """Trường hợp cụ thể đã gây bug: TotChol/DirectChol phải bị loại khỏi baseline."""
    cfg = DC["hypertension_nhanes"]
    baseline = _select_baseline_numeric_features(cfg)
    assert "TotChol" not in baseline and "DirectChol" not in baseline, \
        f"Baseline Hypertension-NHANES không được chứa TotChol/DirectChol, nhận được {baseline}"


def test_decision_curve_analysis_structure():
    from advanced_evaluation import decision_curve_analysis
    for disease in ["cardio", "diabetes"]:
        dca = decision_curve_analysis(disease, thresholds=[0.1, 0.3, 0.5, 0.7])
        assert "curves" in dca and len(dca["curves"]["threshold"]) == 4
        assert "interpretation" in dca and len(dca["interpretation"]) > 0
        # Net Benefit của "Treat None" luôn phải bằng 0 tại mọi ngưỡng
        assert all(nb == 0.0 for nb in dca["curves"]["net_benefit_none"])
