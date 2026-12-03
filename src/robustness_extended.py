"""
robustness_extended.py — Phase 7 (revision V2)
Đánh giá độ vững TRÊN TẬP TEST ĐỘC LẬP của mô hình đóng băng (artifact split-conformal, huấn luyện trên 60% dữ liệu),
KHÔNG dùng mô hình triển khai đã thấy 100% dữ liệu. Phân biệt rõ:
  random_noise        : nhiễu Gaussian cộng vào không gian đã biến đổi (σ theo SD cột).
  missingness_mcar    : che ngẫu nhiên ô số (MCAR) rồi để preprocessor impute (median của train).
  feature_perturbation: dịch từng biến số +1 SD (đo độ nhạy từng biến; không phải drift thực tế).
  distribution_shift  : dịch đồng thời mọi biến số +0.5 SD; và đánh giá trên nhóm tuổi cao nhất (covariate shift mô phỏng).
KHÔNG phải bằng chứng chống mọi loại data drift thực tế.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import DISEASE_CONFIGS, REPORTS_DIR
from data_pipeline import transform_to_df
import split_conformal as sc

OUT_DIR = os.path.join(REPORTS_DIR, "experiments", "robustness_extended")


def _auc(model, pp, X, y):
    return float(roc_auc_score(y, model.predict_proba(transform_to_df(pp, X))[:, 1]))


def analyze(disease, track="full", seed=0, n_rep=3):
    tag = disease if track == "full" else f"{disease}_screening"
    import joblib
    bundle = joblib.load(os.path.join(sc.CONFORMAL_MODEL_DIR, f"{tag}_frozen_model.pkl"))
    pp, model = bundle["preprocessor"], bundle["model"]
    cal_meta = json.load(open(os.path.join(sc.CONFORMAL_MODEL_DIR, f"{tag}_calibration.json"), encoding="utf-8"))
    X, y, _ = sc._load(disease, track)
    _, _, te = sc.three_way_split(y, cal_meta["split_seed"])
    Xte, yte = X.iloc[te].reset_index(drop=True), y[te]
    num = [c for c in DISEASE_CONFIGS[disease]["numeric_features"] if c in Xte.columns]
    base = _auc(model, pp, Xte, yte)
    out = {"disease": disease, "track": track, "n_test": int(len(yte)), "baseline_test_auc": base,
           "model": bundle["algorithm"], "evaluated_on": "independent test split of the frozen (60%-train) model",
           "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rng = np.random.RandomState(seed)
    A = transform_to_df(pp, Xte)
    sd = A.std(axis=0).replace(0, 1.0).values
    res = []
    for s in (0.05, 0.10, 0.20, 0.30):
        aucs = [roc_auc_score(yte, model.predict_proba(A + rng.normal(0, s, A.shape) * sd)[:, 1]) for _ in range(n_rep)]
        res.append({"sigma_x_sd": s, "auc_mean": float(np.mean(aucs)), "auc_drop": float(base - np.mean(aucs))})
    out["random_noise"] = res
    res = []
    for r in (0.05, 0.10, 0.20, 0.40):
        aucs = []
        for _ in range(n_rep):
            Xm = Xte.copy()
            for c in num:
                Xm.loc[rng.rand(len(Xm)) < r, c] = np.nan
            aucs.append(_auc(model, pp, Xm, yte))
        res.append({"missing_rate": r, "auc_mean": float(np.mean(aucs)), "auc_drop": float(base - np.mean(aucs))})
    out["missingness_mcar"] = res
    fp = []
    for c in num:
        Xp = Xte.copy(); Xp[c] = Xp[c] + Xte[c].std()
        fp.append({"feature": c, "auc_after_plus1sd": _auc(model, pp, Xp, yte), "auc_drop": float(base - _auc(model, pp, Xp, yte))})
    out["feature_perturbation_plus1sd"] = sorted(fp, key=lambda r: -r["auc_drop"])
    Xs = Xte.copy()
    for c in num:
        Xs[c] = Xs[c] + 0.5 * Xte[c].std()
    from sklearn.metrics import brier_score_loss
    p0 = model.predict_proba(A)[:, 1]
    p1 = model.predict_proba(transform_to_df(pp, Xs))[:, 1]
    out["distribution_shift"] = {"all_numeric_plus_0.5sd_auc": _auc(model, pp, Xs, yte),
                                 "mean_predicted_prob_baseline": float(p0.mean()), "mean_predicted_prob_shifted": float(p1.mean()),
                                 "brier_baseline": float(brier_score_loss(yte, p0)), "brier_shifted": float(brier_score_loss(yte, p1)),
                                 "note": ("AUC dựa trên thứ hạng nên bất biến với dịch chuyển hằng số của mô hình tuyến tính; "
                                          "ảnh hưởng của dịch chuyển nằm ở hiệu chuẩn (mean prob, Brier), không ở AUC.")}
    age = DISEASE_CONFIGS[disease]["shared_map"].get("age_years")
    if age in Xte.columns:
        m = Xte[age] >= Xte[age].quantile(0.75)
        if yte[m].min() != yte[m].max():
            out["distribution_shift"]["oldest_quartile_subset_auc"] = _auc(model, pp, Xte[m], yte[m])
            out["distribution_shift"]["oldest_quartile_n"] = int(m.sum())
    out["limits"] = ["Gaussian noise/MCAR/dịch chuyển mô phỏng KHÔNG đại diện cho data drift thực tế.",
                     "Đánh giá trên một tập test độc lập duy nhất (một seed chia dữ liệu)."]
    return out


def run_all(out_dir=None, log=print):
    out_dir = out_dir or OUT_DIR
    os.makedirs(out_dir, exist_ok=True)
    for d, t in [("hypertension_nhanes", "full"), ("cardio", "full"), ("diabetes", "full"), ("hypertension", "full")]:
        log(f"[robustness] {d}")
        r = analyze(d, t)
        with open(os.path.join(out_dir, f"{d}_robustness_extended.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    run_all(log=lambda m: print(m, flush=True))
