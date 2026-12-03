"""
label_validity_extended.py
==========================
Nâng cấp Label Validity Assessment (revision V2, Phase 8.2). Bổ sung cho data_quality.check_label_validity():
  * Kiểm tra đầu vào: đơn vị/khoảng giá trị/thiếu của biến định nghĩa.
  * Cohen's d + CI (Hedges & Olkin), Mann-Whitney U (+ rank-biserial), AUC đơn biến + CI (DeLong), KS test phân phối.
  * Label-feature consistency: so nhãn với các quy tắc lâm sàng chuẩn áp lên biến định nghĩa
    (agreement, Cohen's kappa, ma trận nhầm lẫn). Quy tắc được thử là QUY TẮC CHUẨN, không phải quy tắc nguồn tạo nhãn
    (quy tắc tạo nhãn gốc KHÔNG được biết).
  * Sensitivity analysis: đổi ngưỡng (d, AUC), loại ngoại lai huyết áp, tập con.
  * Subgroup analysis: giới tính, nhóm tuổi (và quốc gia nếu có) — kiểm tra tín hiệu có bị che trong nhóm con không.
Kết luận được diễn đạt thận trọng: bằng chứng NHẤT QUÁN VỚI việc nhãn không liên hệ với biến định nghĩa,
KHÔNG chứng minh nhãn được sinh ngẫu nhiên hoàn toàn.
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, cohen_kappa_score, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, REPORTS_DIR
from data_pipeline import load_raw, clean
from stat_tests import _delong_cov

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "label_validity")

PLAUSIBLE = {  # khoảng sinh lý rộng để phát hiện sai đơn vị
    "Systolic_BP": (60, 260), "Diastolic_BP": (30, 150), "BPSysAve": (60, 260), "BPDiaAve": (30, 150),
    "ap_hi": (60, 260), "ap_lo": (30, 200), "cholesterol": (1, 3),
    "HbA1c_level": (3, 15), "blood_glucose_level": (40, 600),
}
RULES = {
    "hypertension": {
        "ACC/AHA 2017 (SBP>=130 or DBP>=80)": lambda d: ((d["Systolic_BP"] >= 130) | (d["Diastolic_BP"] >= 80)),
        "ESC/JNC7-style (SBP>=140 or DBP>=90)": lambda d: ((d["Systolic_BP"] >= 140) | (d["Diastolic_BP"] >= 90)),
    },
    "hypertension_nhanes": {
        "ACC/AHA 2017 (SBP>=130 or DBP>=80)": lambda d: ((d["BPSysAve"] >= 130) | (d["BPDiaAve"] >= 80)),
    },
    "diabetes": {
        "HbA1c>=6.5": lambda d: d["HbA1c_level"] >= 6.5,
        "HbA1c>=6.5 or glucose>=200 (loại mẫu đo glucose không rõ)": lambda d: (d["HbA1c_level"] >= 6.5) | (d["blood_glucose_level"] >= 200),
    },
    "cardio": {},  # nhãn 'cardio' không được định nghĩa bằng BP; chỉ báo cáo thống kê liên hệ
}


def cohens_d_ci(pos, neg, alpha=0.05):
    n1, n2 = len(pos), len(neg)
    s = np.sqrt(((n1 - 1) * pos.var(ddof=1) + (n2 - 1) * neg.var(ddof=1)) / (n1 + n2 - 2))
    d = 0.0 if s == 0 else (pos.mean() - neg.mean()) / s
    se = np.sqrt((n1 + n2) / (n1 * n2) + d ** 2 / (2 * (n1 + n2)))
    z = stats.norm.ppf(1 - alpha / 2)
    return float(d), float(d - z * se), float(d + z * se)


def auc_ci(y, x, alpha=0.05):
    y = np.asarray(y).astype(int); x = np.asarray(x, dtype=float)
    if len(np.unique(y)) < 2 or len(y) < 20:
        return {"auc": float("nan"), "ci_lower": float("nan"), "ci_upper": float("nan")}
    aucs, cov, _, _ = _delong_cov(np.vstack([x, x]), y)
    se = float(np.sqrt(max(cov[0, 0], 0)))
    z = stats.norm.ppf(1 - alpha / 2)
    return {"auc": float(aucs[0]), "ci_lower": float(aucs[0] - z * se), "ci_upper": float(aucs[0] + z * se)}


def feature_stats(df, feat):
    x = df[feat].astype(float)
    ok = x.notna()
    y = df.loc[ok, "_label"].values
    x = x[ok].values
    pos, neg = pd.Series(x[y == 1]), pd.Series(x[y == 0])
    if len(pos) < 3 or len(neg) < 3:
        return {"feature": feat, "n": int(len(x)), "note": "quá ít mẫu một lớp"}
    d, dlo, dhi = cohens_d_ci(pos, neg)
    u, p = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    a = auc_ci(y, x)
    ks = stats.ks_2samp(pos, neg)
    return {"feature": feat, "n": int(len(x)), "n_pos": int(len(pos)), "n_neg": int(len(neg)),
            "mean_pos": float(pos.mean()), "mean_neg": float(neg.mean()), "sd_pos": float(pos.std()), "sd_neg": float(neg.std()),
            "cohens_d": d, "cohens_d_ci95": [dlo, dhi],
            "mannwhitney_U": float(u), "mannwhitney_p": float(p),
            "rank_biserial": float(2 * u / (len(pos) * len(neg)) - 1),
            "auc_raw_direction": a["auc"], "auc_ci95": [a["ci_lower"], a["ci_upper"]],
            "auc_oriented": float(max(a["auc"], 1 - a["auc"])),
            "ks_statistic": float(ks.statistic), "ks_p": float(ks.pvalue)}


def input_validation(df, feats):
    out = []
    for f in feats:
        x = df[f].astype(float)
        lo, hi = PLAUSIBLE.get(f, (-np.inf, np.inf))
        out.append({"feature": f, "min": float(x.min()), "max": float(x.max()), "missing_pct": float(x.isna().mean() * 100),
                    "plausible_range": [lo, hi], "pct_outside_plausible": float(((x < lo) | (x > hi)).mean() * 100)})
    return out


def consistency(df, rules):
    res = []
    y = df["_label"].values
    for name, fn in rules.items():
        try:
            r = fn(df).astype(int).values
        except KeyError:
            continue
        cm = confusion_matrix(y, r, labels=[0, 1]).tolist()
        res.append({"rule": name, "agreement": float((r == y).mean()),
                    "cohens_kappa": float(cohen_kappa_score(y, r)), "confusion_matrix_label_rows_rule_cols": cm,
                    "rule_positive_rate": float(r.mean()), "label_positive_rate": float(y.mean()),
                    "interpretation_limit": "Quy tắc chuẩn thử nghiệm; không phải quy tắc tạo nhãn thật của nguồn (không rõ)."})
    return res


def analyze(disease, log=print):
    cfg = DISEASE_CONFIGS[disease]
    df = clean(disease, load_raw(disease))
    defining = [c for c in cfg.get("defining_features", []) if c in df.columns]
    res = {"disease": disease, "n": int(len(df)), "positive_rate": float(df["_label"].mean()),
           "defining_features": defining, "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    res["input_validation"] = input_validation(df, defining)
    res["defining_feature_stats"] = [feature_stats(df, f) for f in defining]
    # Mọi đặc trưng số: có BIẾN NÀO liên hệ với nhãn không
    num = [c for c in cfg["numeric_features"] if c in df.columns]
    allstats = [feature_stats(df, f) for f in num]
    res["all_numeric_features_univariate"] = [{"feature": s["feature"], "auc_oriented": s.get("auc_oriented"),
                                               "cohens_d": s.get("cohens_d"), "mannwhitney_p": s.get("mannwhitney_p")} for s in allstats]
    res["max_univariate_auc_any_numeric_feature"] = float(np.nanmax([s.get("auc_oriented", np.nan) for s in allstats])) if allstats else None
    res["label_feature_consistency"] = consistency(df, RULES.get(disease, {}))

    # Sensitivity: ngưỡng (d, AUC) và loại ngoại lai
    sens = []
    for d_th in (0.1, 0.2, 0.3, 0.5):
        for a_th in (0.55, 0.6, 0.7):
            n_sig = sum(1 for s in res["defining_feature_stats"] if s.get("mannwhitney_p", 1) < 0.05
                        and (abs(s["cohens_d"]) >= d_th or s["auc_oriented"] >= a_th))
            sens.append({"d_threshold": d_th, "auc_threshold": a_th, "n_significant": n_sig, "n_defining": len(defining)})
    res["sensitivity_thresholds"] = sens
    outlier_rows = []
    sub = df.copy()
    for f in defining:
        lo, hi = PLAUSIBLE.get(f, (-np.inf, np.inf))
        sub = sub[(sub[f] >= lo) & (sub[f] <= hi)]
    if len(sub) < len(df):
        outlier_rows = [feature_stats(sub, f) for f in defining]
    res["sensitivity_exclude_implausible"] = {"n_after": int(len(sub)), "stats": outlier_rows}

    # Subgroup
    groups = {}
    gcol = cfg.get("gender_col")
    if gcol in df.columns:
        groups["gender"] = df[gcol].astype(str)
    agecol = cfg["shared_map"].get("age_years")
    if agecol in df.columns:
        groups["age_group"] = pd.cut(df[agecol], [0, 40, 60, 200], labels=["<40", "40-59", ">=60"], right=False).astype(str)
    if "Country" in df.columns:
        top = df["Country"].value_counts().head(5).index
        groups["country_top5"] = df["Country"].where(df["Country"].isin(top), "other").astype(str)
    sg = []
    for gname, labels in groups.items():
        for lv in sorted(labels.unique()):
            m = labels == lv
            if m.sum() < 200 or df.loc[m, "_label"].nunique() < 2:
                continue
            for f in defining:
                s = feature_stats(df[m], f)
                if "cohens_d" in s:
                    sg.append({"group_variable": gname, "level": lv, "feature": f, "n": s["n"], "cohens_d": s["cohens_d"],
                               "auc_oriented": s["auc_oriented"], "mannwhitney_p": s["mannwhitney_p"]})
    res["subgroup_analysis"] = sg
    if sg:
        pv = np.array([s["mannwhitney_p"] for s in sg])
        res["subgroup_note"] = (f"{len(sg)} kiểm định nhóm con; số có p<0.05 (chưa hiệu chỉnh): {int((pv < 0.05).sum())}; "
                                f"p<0.05/{len(sg)} (Bonferroni): {int((pv < 0.05 / len(sg)).sum())}. Khoảng AUC các nhóm: "
                                f"{min(s['auc_oriented'] for s in sg):.3f}–{max(s['auc_oriented'] for s in sg):.3f}.")
    res["conclusion_limits"] = ("Bằng chứng nhất quán/không nhất quán với biến định nghĩa chỉ dựa trên thống kê mô tả của dữ liệu này. "
                                "Không kết luận cơ chế sinh nhãn (ví dụ 'ngẫu nhiên hoàn toàn') và không khẳng định nguồn gốc dữ liệu.")
    return res


def run_all(out_dir=None, log=print):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    allres = {}
    for d in ["hypertension", "hypertension_nhanes", "cardio", "diabetes"]:
        log(f"[{d}] ...")
        allres[d] = analyze(d)
        with open(os.path.join(out_dir, f"{d}_label_validity_extended.json"), "w", encoding="utf-8") as f:
            json.dump(allres[d], f, ensure_ascii=False, indent=1, default=float)
    return allres


if __name__ == "__main__":
    run_all(log=lambda m: print(m, flush=True))
