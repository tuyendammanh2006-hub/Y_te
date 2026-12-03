"""
model_card.py
==============
Sinh Model Card chuẩn hoá (JSON + Markdown) cho mỗi bệnh — theo tinh thần
"Model Cards for Model Reporting" (Mitchell et al., 2019, Google/HuggingFace),
một thực hành MLOps phổ biến để công khai minh bạch: mô hình là gì, dùng để
làm gì (và KHÔNG nên dùng để làm gì), huấn luyện/đánh giá thế nào, hạn chế và
cân nhắc đạo đức ra sao — tất cả trong 1 tài liệu ngắn gọn, dễ tra cứu.

Đọc dữ liệu đã có sẵn (KHÔNG tính toán lại gì): best_model_metadata.json,
metrics_comparison.csv, advanced_evaluation.json, data_quality_report.json.
Vì vậy PHẢI chạy sau train_models.py và advanced_evaluation.py.

Lưu ra:
  reports/model_cards/{disease}_model_card.json
  reports/model_cards/{disease}_model_card.md

Chạy: python model_card.py
"""
import os
import json
import pandas as pd

from config import DISEASE_CONFIGS, MODELS_DIR, REPORTS_DIR
from cv_utils import official_nested_metrics, NestedCVArtifactError

CARD_DIR = os.path.join(REPORTS_DIR, "model_cards")

# Bối cảnh lâm sàng/hạn chế biết trước cho từng bệnh — không suy diễn chung
# chung, mà phản ánh đúng phát hiện thực nghiệm cụ thể của đề tài này.
DISEASE_NOTES = {
    "hypertension": {
        "intended_use": "KHÔNG khuyến nghị sử dụng — xem cảnh báo dưới.",
        "caution": (
            "⚠️ Model Diagnostics và 5 phương pháp độc lập khác (tương quan, Mutual "
            "Information, SHAP, Label Validity Check, Robustness Analysis) đều xác nhận bộ "
            "dữ liệu Kaggle này không mang tín hiệu dự đoán thật (AUC≈0,4993, ngang ngẫu "
            "nhiên). Model Card này được sinh ra đầy đủ như mọi bệnh khác để MINH BẠCH hoá "
            "phát hiện này, không phải để khuyến khích sử dụng mô hình."
        ),
    },
    "cardio": {
        "intended_use": (
            "Hỗ trợ sàng lọc sơ bộ nguy cơ bệnh tim mạch dựa trên các chỉ số lâm sàng cơ "
            "bản (tuổi, huyết áp, cholesterol, glucose, BMI, lối sống)."
        ),
        "caution": (
            "Mô hình bỏ sót (FN) nhiều hơn ở nhóm BMI bình thường và nhóm tuổi 40-60 — xem "
            "Error Analysis. KHÔNG loại trừ nguy cơ tim mạch chỉ vì bệnh nhân có BMI bình "
            "thường hoặc còn trẻ."
        ),
    },
    "diabetes": {
        "intended_use": (
            "Hỗ trợ sàng lọc sơ bộ nguy cơ đái tháo đường type 2 dựa trên tuổi, BMI, "
            "HbA1c, glucose máu, tăng huyết áp, bệnh tim mạch, tiền sử hút thuốc."
        ),
        "caution": (
            "HbA1c/glucose máu gần như định nghĩa ra chẩn đoán — Track A (sàng lọc, không "
            "xét nghiệm) có AUC thấp hơn đáng kể (~0,15), chỉ nên dùng làm bước sàng lọc sơ "
            "bộ, không thay thế xét nghiệm."
        ),
    },
    "hypertension_nhanes": {
        "intended_use": (
            "Hỗ trợ sàng lọc sơ bộ nguy cơ tăng huyết áp từ yếu tố lối sống (KHÔNG dùng "
            "huyết áp đo được làm đầu vào, tránh dự đoán vòng tròn). Nguồn dữ liệu: NHANES "
            "(CDC, khảo sát dân số Hoa Kỳ) — cần đánh giá lại mức độ phù hợp trước khi áp "
            "dụng cho dân số Việt Nam."
        ),
        "caution": (
            "Mô hình bỏ sót (FN) nhiều hơn ở người <40 tuổi — nhóm hưởng lợi nhiều nhất từ "
            "phát hiện sớm. Có chênh lệch Demographic Parity ~19,6% theo giới tính (xem "
            "Fairness Analysis + Fairness Mitigation)."
        ),
    },
}


def _fmt(x, nd=4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)


def build_model_card(disease, adv_eval, dq_report):
    cfg = DISEASE_CONFIGS[disease]
    with open(os.path.join(MODELS_DIR, f"{disease}_best_model_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    # FAIL LOUDLY nếu chưa rerun bằng pipeline Nested CV — KHÔNG âm thầm
    # sinh Model Card bằng số liệu legacy (Pooled OOF, có thiên lệch chọn
    # best-of-5 hậu nghiệm).
    official = official_nested_metrics(meta)
    op = meta.get("official_performance", {})
    notes = DISEASE_NOTES.get(disease, {})
    d_eval = adv_eval.get(disease, {})
    dq = dq_report.get(disease, {})

    card = {
        "model_name": f"{disease}_best_model",
        "disease_label_vi": cfg["label_vi"],
        "algorithm": meta["best_model_name"],
        "version": "v2 (Nested Stratified 5-Fold CV, Outer OOF)",
        "evaluation_method": official.get("evaluation_method") or meta.get("evaluation_method"),
        "training_data": {
            "n_total": meta.get("n_total"),
            "positive_rate": meta.get("positive_rate"),
            "numeric_features": cfg["numeric_features"],
            "categorical_features": cfg["categorical_features"],
            "dataset_health_score": dq.get("health_score"),
            "dataset_health_status": dq.get("overall_status"),
        },
        "performance": {
            "source": "nested_cv_outer_oof",
            "is_official_performance": True,
            "outer_splits": official.get("outer_splits"),
            "inner_splits": official.get("inner_splits"),
            "roc_auc_oof": official["roc_auc"],  # Nested Outer OOF — CHÍNH THỨC
            "roc_auc_ci_95": d_eval.get("bootstrap_ci", {}).get("auc_summary_str"),
            "brier_score": op.get("brier_score", d_eval.get("calibration", {}).get("brier_score")),
            "f1_score": op.get("Test F1-Score"),
            "precision": op.get("Test Precision"),
            "recall": op.get("Test Recall (Sensitivity)"),
            "mcc": op.get("Test MCC"),
            "average_precision": op.get("average_precision", d_eval.get("pr_curve", {}).get("average_precision")),
        },
        "deployment_model_selection_non_official": {
            # Full-data CV: chỉ dùng để CHỌN thuật toán triển khai, KHÔNG phải
            # ước lượng hiệu năng unbiased — giữ lại để minh bạch, không dùng
            # để báo cáo "mô hình đạt AUC X" trong NCKH.
            "roc_auc_full_data_cv": meta.get("deployment_model_selection", {}).get("full_data_cv_roc_auc"),
            "note": meta.get("deployment_model_selection", {}).get("note"),
        },
        "fairness": {
            "equal_opportunity_diff_gender": d_eval.get("fairness", {}).get("equal_opportunity_diff"),
            "demographic_parity_diff_gender": d_eval.get("fairness", {}).get("demographic_parity_diff"),
            "mitigation_available": d_eval.get("fairness_mitigation") is not None,
        },
        "robustness": {
            "max_auc_drop_30pct_noise": d_eval.get("robustness", {}).get("max_auc_drop"),
        },
        "overfitting_check": None,  # điền từ model_diagnostics.json ở run_all() bên dưới
        "intended_use": notes.get("intended_use", "Hỗ trợ sàng lọc/tham khảo, không thay thế chẩn đoán y khoa."),
        "out_of_scope_use": (
            "KHÔNG dùng để tự chẩn đoán, tự điều trị, hoặc thay thế tư vấn/xét nghiệm y "
            "khoa. KHÔNG dùng cho dân số/độ tuổi ngoài phạm vi dữ liệu huấn luyện."
        ),
        "caution": notes.get("caution", ""),
        "ethical_considerations": (
            "Recommendation Engine là rule-based, không phải hệ chẩn đoán được kiểm chứng "
            "lâm sàng. Xem Fairness Analysis để biết chênh lệch hiệu năng giữa các nhóm "
            "nhân khẩu học trước khi triển khai cho một quần thể cụ thể."
        ),
    }
    return card


def render_markdown(card, disease):
    perf = card["performance"]
    lines = [
        f"# Model Card — {card['disease_label_vi']} ({disease})",
        "",
        f"**Thuật toán:** {card['algorithm']}  ",
        f"**Phiên bản:** {card['version']}  ",
        f"**Phương pháp đánh giá:** {card['evaluation_method']}",
        "",
        "## Hiệu năng (đánh giá bằng Nested Stratified 5-Fold CV, Outer Out-Of-Fold — CHÍNH THỨC)",
        f"- ROC-AUC: **{_fmt(perf['roc_auc_oof'])}** ({perf.get('roc_auc_ci_95', 'N/A')})",
        f"- Brier Score: {_fmt(perf.get('brier_score'))}",
        f"- F1-Score: {_fmt(perf.get('f1_score'))} | Precision: {_fmt(perf.get('precision'))} | Recall: {_fmt(perf.get('recall'))}",
        f"- MCC: {_fmt(perf.get('mcc'))} | Average Precision: {_fmt(perf.get('average_precision'))}",
        "",
        "## Dữ liệu huấn luyện",
        f"- Cỡ mẫu: {card['training_data']['n_total']} | Tỉ lệ dương tính: {_fmt(card['training_data']['positive_rate'])}",
        f"- Dataset Health Score: {card['training_data']['dataset_health_score']}/100 ({card['training_data']['dataset_health_status']})",
        f"- Đặc trưng số: {', '.join(card['training_data']['numeric_features'])}",
        f"- Đặc trưng hạng mục: {', '.join(card['training_data']['categorical_features'])}",
        "",
        "## Công bằng (Fairness)",
        f"- Equal Opportunity Diff (giới tính): {_fmt(card['fairness']['equal_opportunity_diff_gender'])}",
        f"- Demographic Parity Diff (giới tính): {_fmt(card['fairness']['demographic_parity_diff_gender'])}",
        f"- Có phương án Fairness Mitigation: {'Có' if card['fairness']['mitigation_available'] else 'Không'}",
        "",
        "## Độ ổn định (Robustness)",
        f"- AUC giảm tối đa khi nhiễu 30%: {_fmt(card['robustness']['max_auc_drop_30pct_noise'])}",
        "",
        "## Mục đích sử dụng",
        f"**Nên dùng cho:** {card['intended_use']}",
        "",
        f"**KHÔNG dùng cho:** {card['out_of_scope_use']}",
        "",
        "## Lưu ý quan trọng",
        card["caution"] if card["caution"] else "_Không có lưu ý đặc biệt ngoài các mục trên._",
        "",
        "## Cân nhắc đạo đức",
        card["ethical_considerations"],
    ]
    return "\n".join(lines)


def run_all():
    os.makedirs(CARD_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, "advanced_evaluation.json"), encoding="utf-8") as f:
        adv_eval = json.load(f)
    dq_path = os.path.join(REPORTS_DIR, "data_quality_report.json")
    dq_report = {}
    if os.path.exists(dq_path):
        with open(dq_path, encoding="utf-8") as f:
            dq_report = json.load(f)

    diag_path = os.path.join(REPORTS_DIR, "model_diagnostics.json")
    diag_by_disease = {}
    if os.path.exists(diag_path):
        with open(diag_path, encoding="utf-8") as f:
            diag = json.load(f)
        for r in diag["model_diagnostics"]:
            if r["track"] == "full":
                diag_by_disease[r["disease"]] = r

    for disease in DISEASE_CONFIGS:
        try:
            card = build_model_card(disease, adv_eval, dq_report)
        except NestedCVArtifactError as e:
            print(f"  [SKIP {disease}] {e}")
            continue
        if disease in diag_by_disease:
            d = diag_by_disease[disease]
            card["overfitting_check"] = {
                "auc_in_sample": d["auc_train"], "auc_oof": d["auc_test"],
                "gap": d["gap_train_minus_test"], "verdict": d["verdict"],
            }

        with open(os.path.join(CARD_DIR, f"{disease}_model_card.json"), "w", encoding="utf-8") as f:
            json.dump(card, f, ensure_ascii=False, indent=2, default=str)
        with open(os.path.join(CARD_DIR, f"{disease}_model_card.md"), "w", encoding="utf-8") as f:
            f.write(render_markdown(card, disease))
        print(f"Đã sinh Model Card cho {disease}")

    print(f"\nĐã lưu {len(DISEASE_CONFIGS)} Model Card vào reports/model_cards/")


if __name__ == "__main__":
    run_all()
