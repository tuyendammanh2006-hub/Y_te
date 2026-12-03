"""
health_score_analysis.py
========================
Sensitivity + Ablation cho Dataset Health Score (revision V2, Phase 5). KHÔNG đổi trọng số/ngưỡng gốc.

Đầu vào: reports/experiments/label_noise_experiment/results.csv (trạng thái các kiểm tra theo từng lần chạy nhiễu,
chỉ cho các seed < N_SEEDS_HEALTH) + reports/data_quality_report.json (trạng thái Missing/Duplicate, không phụ thuộc nhãn).

Phân tích:
  A. Ablation: Full / bỏ Label Validity / bỏ Leakage / bỏ Missingness / chỉ Traditional (Missing+Duplicate+Balance+Leakage) /
     từng chỉ báo riêng lẻ. Với mỗi biến thể: điểm trung bình theo mức nhiễu, và khả năng phân biệt dữ liệu sạch (ρ=0) với
     dữ liệu nhiễu (ROC-AUC trên các lần chạy), cho từng dạng nhiễu.
  B. Weight sensitivity: nhiễu nhân tính U(0.5,1.5) lên trọng số (200 lần), đo độ lệch khả năng phân biệt.
  C. Threshold sensitivity (Label Validity): lưới (d, AUC) tái chạy trên nhãn nhiễu tái tạo bằng cùng seed (xác định).
  D. Dữ liệu thật: điểm Health Score của 4 dataset khi bỏ/giữ từng thành phần.
Giới hạn: Health Score là framework đề xuất, chưa được kiểm chứng ngoài nghiên cứu này; trọng số chủ quan.
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import REPORTS_DIR, DISEASE_CONFIGS
import data_quality as dq

NOISE_DIR = os.path.join(REPORTS_DIR, "experiments", "label_noise_experiment")
OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "health_score_sensitivity")
W = dq.HEALTH_SCORE_WEIGHTS
CHECKS = list(W)
COL = {"Class Balance": "chk_class_balance_status",
       "Univariate Leakage Risk Screening": "chk_univariate_leakage_risk_screening_status",
       "Label Validity": "chk_label_validity_status",
       "Feature Importance Consistency": "chk_feature_importance_consistency_status"}
VARIANTS = {
    "Full": CHECKS,
    "Without Label Validity": [c for c in CHECKS if c != "Label Validity"],
    "Without Leakage Risk": [c for c in CHECKS if c != "Univariate Leakage Risk Screening"],
    "Without Missingness": [c for c in CHECKS if c != "Missing Values"],
    "Traditional only (no Label Validity, no Feature-Importance)": ["Missing Values", "Duplicate Rows", "Class Balance", "Univariate Leakage Risk Screening"],
    "Label Validity only": ["Label Validity"],
    **{f"Only {c}": [c] for c in CHECKS if c != "Label Validity"},
}


def score(statuses, include, weights=None):
    weights = weights or W
    num = den = 0.0
    for c in include:
        s = statuses.get(c)
        if s is None or s == dq.NA:
            continue
        den += weights[c]
        num += weights[c] * dq.STATUS_SCORE_FRACTION.get(s, 0.0)
    return 100.0 * num / den if den else float("nan")


def _static_statuses(quality_report, disease):
    st = {c["check"]: c["status"] for c in quality_report[disease]["checks"]}
    return {"Missing Values": st["Missing Values"], "Duplicate Rows": st["Duplicate Rows"]}


def build_run_table(res, quality_report, variants=VARIANTS, weights=None):
    rows = []
    h = res.dropna(subset=[COL["Label Validity"]])
    for _, r in h.iterrows():
        st = dict(_static_statuses(quality_report, r["dataset"]))
        for c, col in COL.items():
            st[c] = r[col]
        for vname, inc in variants.items():
            rows.append({"dataset": r["dataset"], "noise_type": r["noise_type"], "noise_level": r["noise_level"],
                         "seed": r["seed"], "variant": vname, "score": score(st, inc, weights)})
    return pd.DataFrame(rows)


def discrimination(run_df):
    """ROC-AUC của (100-score) trong việc tách các lần chạy ρ>0 khỏi ρ=0, theo dataset/dạng nhiễu/biến thể/mức."""
    out = []
    for (d, t, v), g in run_df.groupby(["dataset", "noise_type", "variant"]):
        clean = g[g["noise_level"] == 0.0]["score"].values
        if len(clean) == 0:
            continue
        for rho, gg in g[g["noise_level"] > 0].groupby("noise_level"):
            noisy = gg["score"].values
            lab = np.r_[np.zeros(len(clean)), np.ones(len(noisy))]
            sc = 100 - np.r_[clean, noisy]
            auc = float(roc_auc_score(lab, sc)) if len(np.unique(sc)) > 1 else 0.5  # hằng số ⇒ không phân biệt
            out.append({"dataset": d, "noise_type": t, "variant": v, "noise_level": rho,
                        "score_clean_mean": float(np.mean(clean)), "score_noisy_mean": float(np.mean(noisy)),
                        "score_drop": float(np.mean(clean) - np.mean(noisy)), "discrimination_auc": auc,
                        "n_clean_runs": int(len(clean)), "n_noisy_runs": int(len(noisy))})
    return pd.DataFrame(out)


def weight_sensitivity(res, quality_report, n_draws=200, seed=0):
    rng = np.random.RandomState(seed)
    full = {"Full": CHECKS}
    out = []
    for i in range(n_draws):
        w = {c: W[c] * rng.uniform(0.5, 1.5) for c in CHECKS}
        tab = build_run_table(res, quality_report, variants=full, weights=w)
        disc = discrimination(tab)
        sub = disc[(disc["noise_type"] == "symmetric") & (disc["noise_level"] == 0.2)]
        for _, r in sub.iterrows():
            out.append({"draw": i, "dataset": r["dataset"], "score_drop": r["score_drop"], "discrimination_auc": r["discrimination_auc"]})
    df = pd.DataFrame(out)
    return df.groupby("dataset").agg(score_drop_min=("score_drop", "min"), score_drop_max=("score_drop", "max"),
                                     disc_auc_min=("discrimination_auc", "min"), disc_auc_max=("discrimination_auc", "max"),
                                     n_draws=("draw", "nunique")).reset_index()


def threshold_sensitivity(datasets, levels, seeds=(0, 1, 2), noise_type="symmetric"):
    """Tái tạo nhãn nhiễu (xác định theo seed) và đổi ngưỡng Label Validity."""
    import label_noise_experiment as ln
    rows = []
    saved = dict(dq.THRESHOLDS)
    try:
        for d in datasets:
            cfg, df, y, defining, Zdef, bw = ln._prepare(d)
            for d_th in (0.1, 0.2, 0.3, 0.5):
                for a_th in (0.55, 0.6, 0.7):
                    dq.THRESHOLDS["label_validity_d"], dq.THRESHOLDS["label_validity_auc"] = d_th, a_th
                    for rho in levels:
                        for s in seeds:
                            rng = np.random.RandomState(ln._seed(ln.BASE_SEED, d, noise_type, rho, s))
                            yn, _ = ln.inject_noise(y, noise_type, rho, rng, bw)
                            ds, _ = ln.dataset_level_detector(df, yn, cfg)
                            rows.append({"dataset": d, "d_threshold": d_th, "auc_threshold": a_th, "noise_level": rho,
                                         "seed": s, "flagged": bool(ds["flagged"])})
    finally:
        dq.THRESHOLDS.clear(); dq.THRESHOLDS.update(saved)
    df = pd.DataFrame(rows)
    return df.groupby(["dataset", "d_threshold", "auc_threshold", "noise_level"])["flagged"].mean().reset_index(name="flag_rate")


def real_data_ablation(quality_report):
    rows = []
    for d in quality_report:
        st = {c["check"]: c["status"] for c in quality_report[d]["checks"]}
        for v, inc in VARIANTS.items():
            rows.append({"dataset": d, "variant": v, "score": score(st, inc)})
    return pd.DataFrame(rows)


def run(noise_dir=None, out_dir=None, log=print, with_threshold=True):
    noise_dir = noise_dir or NOISE_DIR
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    res = pd.read_csv(os.path.join(noise_dir, "results.csv"))
    quality = json.load(open(os.path.join(REPORTS_DIR, "data_quality_report.json"), encoding="utf-8"))
    tab = build_run_table(res, quality)
    disc = discrimination(tab)
    disc.to_csv(os.path.join(out_dir, "ablation_discrimination.csv"), index=False)
    real = real_data_ablation(quality)
    real.to_csv(os.path.join(out_dir, "real_data_ablation.csv"), index=False)
    wsens = weight_sensitivity(res, quality)
    wsens.to_csv(os.path.join(out_dir, "weight_sensitivity.csv"), index=False)
    tsens = None
    if with_threshold:
        tsens = threshold_sensitivity(sorted(res["dataset"].unique()), sorted(res["noise_level"].unique()))
        tsens.to_csv(os.path.join(out_dir, "threshold_sensitivity.csv"), index=False)
    # Câu hỏi RQ3: Label Validity có thêm giá trị gì ngoài kiểm tra truyền thống?
    sym = disc[(disc["noise_type"] == "symmetric")]
    piv = sym.pivot_table(index=["dataset", "noise_level"], columns="variant", values="discrimination_auc")
    trad = "Traditional only (no Label Validity, no Feature-Importance)"
    summary = {
        "question": "Label Validity Assessment có đóng góp gì ngoài các kiểm tra Data Quality truyền thống?",
        "metric": "ROC-AUC tách lần chạy nhiễu khỏi lần chạy sạch bằng (100 - Health Score); 0.5 = không phân biệt",
        "discrimination_symmetric_noise": json.loads(piv.reset_index().to_json(orient="records")),
        "mean_discrimination_full": float(sym[sym.variant == "Full"]["discrimination_auc"].mean()),
        "mean_discrimination_traditional_only": float(sym[sym.variant == trad]["discrimination_auc"].mean()),
        "mean_discrimination_without_label_validity": float(sym[sym.variant == "Without Label Validity"]["discrimination_auc"].mean()),
        "mean_discrimination_label_validity_only": float(sym[sym.variant == "Label Validity only"]["discrimination_auc"].mean()),
        "weight_sensitivity": json.loads(wsens.to_json(orient="records")),
        "real_data_scores": json.loads(real.to_json(orient="records")),
        "caveats": [
            "Health Score là framework đề xuất, chưa được cộng đồng công nhận; trọng số chủ quan.",
            "Label Validity chỉ hoạt động khi có biến định nghĩa lâm sàng (defining_features) và nhãn có quan hệ kỳ vọng với chúng.",
            "Thí nghiệm dùng nhiễu nhân tạo; không chứng minh khả năng phát hiện nhiễu nhãn thực tế khác.",
            "Số lần chạy cho Health Score: chỉ các seed đầu (xem configuration.json của label_noise_experiment).",
        ],
    }
    if tsens is not None:
        summary["threshold_sensitivity_flag_rate_symmetric"] = json.loads(tsens.to_json(orient="records"))
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    return summary


if __name__ == "__main__":
    run(log=lambda m: print(m, flush=True))
