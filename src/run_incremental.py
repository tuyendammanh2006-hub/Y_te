"""Chạy advanced_evaluation cho TỪNG bệnh riêng biệt, lưu kết quả ngay sau
mỗi bệnh vào JSON — để nếu môi trường bị gián đoạn giữa chừng, tiến độ đã
hoàn thành không bị mất (khác run_all() vốn chỉ lưu 1 lần ở cuối)."""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, REPORTS_DIR
import advanced_evaluation as ae

OUT_PATH = os.path.join(REPORTS_DIR, "advanced_evaluation.json")


def load_existing():
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def run_one_disease(disease):
    print(f"\n===== Đánh giá chuyên sâu: {disease} =====")
    calib = ae.calibration_analysis(disease)
    err = ae.error_analysis(disease)
    mcnemar = ae.mcnemar_test(disease)
    delong = ae.delong_test(disease)
    pr_curve = ae.pr_curve_analysis(disease)
    shap_interaction = ae.shap_interaction_analysis(disease)
    cv5 = ae.cross_validation_analysis(disease)
    ablation = ae.ablation_study(disease)
    fairness = ae.fairness_analysis(disease)
    robustness = ae.robustness_analysis(disease)
    boot_ci = ae.bootstrap_auc_ci(disease)
    conformal = ae.conformal_prediction_analysis(disease, alpha=0.10)
    dca = ae.decision_curve_analysis(disease)
    fair_mitigation = None
    if DISEASE_CONFIGS[disease].get("gender_col"):
        fair_mitigation = ae.fairness_mitigation_group_threshold(disease)
    print(f"  Xong: AUC={boot_ci['summary_str']}, uncertain={conformal['pct_uncertain']*100:.1f}%")

    return {
        "calibration": calib, "error_analysis": err, "bootstrap_ci": boot_ci,
        "conformal_prediction": conformal, "decision_curve": dca,
        "fairness_mitigation": fair_mitigation, "mcnemar": mcnemar, "delong": delong,
        "pr_curve": pr_curve, "shap_interaction": shap_interaction,
        "cross_validation_5fold": cv5, "ablation": ablation,
        "fairness": fairness, "robustness": robustness,
    }


if __name__ == "__main__":
    target_disease = sys.argv[1] if len(sys.argv) > 1 else None
    out = load_existing()
    diseases = [target_disease] if target_disease else list(DISEASE_CONFIGS.keys())
    for disease in diseases:
        out[disease] = run_one_disease(disease)
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2, default=str)
        print(f"  Đã lưu tiến độ vào {OUT_PATH}")

    if not target_disease:
        out["benchmark"] = ae.build_benchmark_table()
        with open(OUT_PATH, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2, default=str)
    print("\nHoàn tất.")
