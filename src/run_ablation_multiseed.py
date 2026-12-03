"""
run_ablation_multiseed.py
==========================
Chạy Ablation Study qua 5 seed khác nhau cho các bệnh có tín hiệu dự đoán
thật (Cardio, Diabetes, Hypertension-NHANES) — bỏ qua Hypertension Kaggle vì
đã có đủ 5 bằng chứng độc lập (mục 3.5/4.8 final_report.md) khẳng định dữ
liệu không có tín hiệu, lặp lại ablation trên đó không mang thêm thông tin
mới và tốn thời gian không cần thiết (174.982 dòng).

Chạy: python run_ablation_multiseed.py
"""
import os
import json
from config import REPORTS_DIR
from advanced_evaluation import ablation_study_multiseed

DISEASES = ["cardio", "diabetes", "hypertension_nhanes"]

if __name__ == "__main__":
    results = {}
    for disease in DISEASES:
        print(f"\n===== Ablation đa seed: {disease} =====")
        r = ablation_study_multiseed(disease)
        results[disease] = r
        for s in r["stages"]:
            print(f"  {s['stage']:<45s} AUC = {s['mean_auc']:.4f} ± {s['std_auc']:.4f} "
                  f"(min={s['min_auc']:.4f}, max={s['max_auc']:.4f})")

    with open(os.path.join(REPORTS_DIR, "ablation_multiseed.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print("\nĐã lưu reports/ablation_multiseed.json")
