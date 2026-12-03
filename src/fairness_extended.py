"""
fairness_extended.py — Phase 7 (revision V2)
Báo cáo công bằng theo nhóm trên Nested Outer OOF: TPR, FPR, PPV, selection rate; Demographic Parity Difference,
Equal Opportunity Difference, Equalized-Odds gap (max(|ΔTPR|,|ΔFPR|)) + CI bootstrap cho chênh lệch (chỉ có điều kiện trên OOF).
Ngưỡng cố định 0.5, KHÔNG điều chỉnh để làm đẹp chỉ số. Không có ngưỡng "chấp nhận được" chung cho mọi ứng dụng y tế.
Các tiêu chí công bằng không thể đồng thời thoả mãn nói chung khi tỷ lệ nền khác nhau (Kleinberg et al. 2016; Chouldechova 2017).
"""
import os, sys, json, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, REPORTS_DIR
from advanced_evaluation import load_oof_data, official_oof_prob

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "fairness_extended")


def group_rates(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    n = len(y)
    return {"n": int(n), "prevalence": float(y.mean()) if n else float("nan"),
            "tpr": tp / (tp + fn) if tp + fn else float("nan"), "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "ppv": tp / (tp + fp) if tp + fp else float("nan"), "selection_rate": (tp + fp) / n if n else float("nan")}


def gaps(rates):
    def rng(k):
        v = [r[k] for r in rates.values() if not np.isnan(r[k])]
        return float(max(v) - min(v)) if len(v) >= 2 else float("nan")
    d = {"demographic_parity_diff": rng("selection_rate"), "equal_opportunity_diff": rng("tpr"), "fpr_diff": rng("fpr"), "ppv_diff": rng("ppv")}
    d["equalized_odds_gap"] = float(np.nanmax([d["equal_opportunity_diff"], d["fpr_diff"]]))
    return d


def analyze_attribute(y, pred, groups, n_boot=200, seed=0, min_n=100):
    levels = [g for g in pd.unique(groups) if (groups == g).sum() >= min_n]
    rates = {str(g): group_rates(y[groups == g], pred[groups == g]) for g in levels}
    if len(rates) < 2:
        return {"groups": rates, "note": "<2 nhóm đủ lớn"}
    base = gaps(rates)
    rng = np.random.RandomState(seed)
    boots = {k: [] for k in base}
    idx_by = {g: np.where(groups == g)[0] for g in levels}
    for _ in range(n_boot):
        rr = {}
        for g, ix in idx_by.items():
            b = rng.choice(ix, size=len(ix), replace=True)
            rr[str(g)] = group_rates(y[b], pred[b])
        gg = gaps(rr)
        for k in base:
            boots[k].append(gg[k])
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in boots.items()}
    return {"groups": rates, "gaps": base, "gaps_bootstrap_ci95_conditional_on_oof": ci,
            "note": "Gap = max−min giữa các nhóm (≥0) nên CI bootstrap bị lệch dương; chỉ mang tính mô tả."}


def analyze(disease, n_boot=200):
    cfg = DISEASE_CONFIGS[disease]
    full_df, _, _, extra = load_oof_data(disease)
    y_prob, y_true, _ = official_oof_prob(disease)
    pred = (y_prob >= 0.5).astype(int)
    y = np.asarray(y_true).astype(int)
    df = full_df[extra].copy()
    out = {"disease": disease, "threshold": 0.5, "source": "nested_cv_outer_oof", "n": int(len(y)),
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    gcol = cfg.get("gender_col")
    if gcol in df.columns:
        g = df[gcol].map(cfg.get("gender_map", {})).fillna(df[gcol].astype(str)).values
        out["sex"] = analyze_attribute(y, pred, g, n_boot)
    if "shared_age" in df.columns:
        ag = pd.cut(df["shared_age"], [0, 40, 60, 200], labels=["<40", "40-60", ">60"], right=False).astype(str).values
        out["age_group"] = analyze_attribute(y, pred, ag, n_boot)
    out["interpretation_limits"] = [
        "Không có ngưỡng chênh lệch chung phù hợp cho mọi ứng dụng y tế; ngưỡng 0.10 chỉ là quy ước tham khảo.",
        "Các tiêu chí (parity, equal opportunity, predictive parity) không thể đồng thời thoả mãn khi tỷ lệ nền khác nhau.",
        "Không điều chỉnh ngưỡng để cải thiện chỉ số; nhóm nhỏ có CI rộng.",
        "Chênh lệch tỷ lệ bệnh nền giữa nhóm (prevalence) có thể khiến parity không phản ánh bất công của mô hình.",
    ]
    return out


def run_all(out_dir=None, log=print):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for d in DISEASE_CONFIGS:
        log(f"[fairness] {d}")
        res[d] = analyze(d)
        with open(os.path.join(out_dir, f"{d}_fairness_extended.json"), "w", encoding="utf-8") as f:
            json.dump(res[d], f, ensure_ascii=False, indent=1, default=float)
    return res


if __name__ == "__main__":
    run_all(log=lambda m: print(m, flush=True))
