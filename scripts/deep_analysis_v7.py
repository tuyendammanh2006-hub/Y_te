#!/usr/bin/env python3
"""V7 deep-dive: bốn phân tích bổ sung quanh MỘT câu hỏi nghiên cứu chính (xem NCKH_RESEARCH_STORY_VN.md).

  A  Hiệu chuẩn của các dự đoán nested OOF đã lưu (repeat_*_probs.npz) + hiệu chuẩn lại bằng cross-fitting.
  B  Decision-curve (net benefit) trên dự đoán đã hiệu chuẩn so với treat-all / treat-none / AgeBMI_LR.
  C  Tính hợp lệ nhãn & rò rỉ đặc trưng: ablation (Diabetes, Cardio), NHANES với/không có BP định nghĩa nhãn,
     Hypertension Kaggle (AUC đơn biến, AUC với BP, kiểm định hoán vị nhãn).
  Mọi phân tích dùng CV 5-fold một seed (hoặc dự đoán đã lưu); chúng KHÔNG thay thế benchmark nested đầy đủ.
"""
from __future__ import annotations
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from config import DISEASE_CONFIGS
from data_pipeline import load_raw, clean
from eval_metrics import full_metric_set
from evaluate_locked_test_v5 import _fast_calibration_params
from scipy.special import expit, logit
BASE = ROOT / "reports/experiments/repeated_nested_cv/research_strict_v3"
OUT = ROOT / "reports/revision_v7_deepdive"; OUT.mkdir(parents=True, exist_ok=True)
SEED = 42
TASKS = {"NHANES CDC": ("hypertension_nhanes_cdc", "hypertension_nhanes_cdc"), "Cardio Screening": ("cardio_screening", "cardio"),
         "Cardio Full": ("cardio", "cardio"), "Diabetes Screening": ("diabetes_screening", "diabetes"), "Diabetes Full": ("diabetes", "diabetes")}


def _load_probs(dirname):
    d = BASE / dirname; idx = pd.read_csv(d / "sample_order_index_map.csv"); y = idx["outcome"].values.astype(int)
    reps = []
    for r in range(5):
        f = d / f"repeat_{r}_probs.npz"
        if f.exists():
            z = np.load(f); reps.append({"p": z["nested_prob"], "fold": z["fold_id"], "age_bmi": z["prob_AgeBMI_LR"] if "prob_AgeBMI_LR" in z.files else None})
    return y, reps


def _crossfit(y, p, fold):
    out = np.zeros_like(p, dtype=float)
    for f in np.unique(fold):
        te = fold == f; s, a = _fast_calibration_params(y[~te], p[~te])
        out[te] = expit(a + s * logit(np.clip(p[te], 1e-7, 1 - 1e-7)))
    return out


def part_A_B():
    rowsA, rowsB, curves = [], [], {}
    for name, (dirn, _) in TASKS.items():
        y, reps = _load_probs(dirn); prev = y.mean(); acc = []
        for rp in reps:
            raw = full_metric_set(y, rp["p"]); pr = _crossfit(y, rp["p"], rp["fold"]); rec = full_metric_set(y, pr)
            acc.append({"auc": raw["roc_auc"], "brier_raw": raw["brier"], "ece_raw": raw["ece"], "slope_raw": raw["calibration_slope"],
                        "citl_raw": raw["calibration_in_the_large"], "brier_recal": rec["brier"], "ece_recal": rec["ece"], "slope_recal": rec["calibration_slope"]})
        a = pd.DataFrame(acc).mean().round(4).to_dict(); rowsA.append({"task": name, "n": len(y), "prevalence": round(float(prev), 4), "repeats": len(reps), **a})
        if "Full" in name and "Diabetes" in name or name == "Cardio Full":
            continue  # DCA chỉ cho các task có thể dùng sàng lọc
        grid = np.linspace(0.02, 0.30, 15) if "Diabetes" in name else np.linspace(0.05, 0.60, 12)
        nb = {k: [] for k in ["model_recal", "model_raw", "age_bmi_recal"]}
        for rp in reps:
            probs = {"model_recal": _crossfit(y, rp["p"], rp["fold"]), "model_raw": rp["p"], "age_bmi_recal": _crossfit(y, rp["age_bmi"], rp["fold"])}
            for k, p in probs.items():
                nb[k].append([((p >= t) & (y == 1)).sum() / len(y) - ((p >= t) & (y == 0)).sum() / len(y) * t / (1 - t) for t in grid])
        df = pd.DataFrame({"task": name, "threshold": grid, "treat_all": prev - (1 - prev) * grid / (1 - grid), "treat_none": 0.0,
                           **{f"nb_{k}": np.mean(v, axis=0) for k, v in nb.items()}}); curves[name] = df
    pd.DataFrame(rowsA).to_csv(OUT / "A_calibration_audit.csv", index=False)
    pd.concat(curves.values()).round(5).to_csv(OUT / "B_decision_curves.csv", index=False)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, len(curves), figsize=(5 * len(curves), 4))
        for a_, (n, d) in zip(np.atleast_1d(ax), curves.items()):
            a_.plot(d.threshold, d.nb_model_recal, label="Model (recalibrated)"); a_.plot(d.threshold, d.nb_age_bmi_recal, "--", label="Age+BMI LR")
            a_.plot(d.threshold, d.treat_all, ":", label="Treat all"); a_.axhline(0, color="k", lw=.8, label="Treat none")
            a_.set_title(n); a_.set_xlabel("Threshold probability"); a_.set_ylabel("Net benefit"); a_.set_ylim(min(-0.02, d.treat_all.min() * 0.3), d.nb_model_recal.max() * 1.25)
        np.atleast_1d(ax)[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "B_decision_curves.png", dpi=140)
    except Exception as e:
        print("plot skipped", e)
    print(pd.DataFrame(rowsA).to_string(index=False))


def _pipe(num, cat, model):
    tf = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                            ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(handle_unknown="ignore"))]), cat)])
    return Pipeline([("t", tf), ("m", model)])


def _models():
    import lightgbm as lgb
    return {"LogReg": lambda: LogisticRegression(max_iter=2000), "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, n_jobs=1, verbose=-1, random_state=SEED)}


def _cv_auc(df, y, num, cat, mk, k=5, seed=SEED):
    aucs = []
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(df, y):
        p = _pipe(num, cat, mk()).fit(df.iloc[tr][num + cat], y[tr]).predict_proba(df.iloc[te][num + cat])[:, 1]; aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(aucs)), float(np.std(aucs, ddof=1))


def _ablate(disease, variants, label):
    cfg = DISEASE_CONFIGS[disease]; df = clean(disease, load_raw(disease), policy="strict_v3").reset_index(drop=True)
    from data_pipeline import get_label
    y = get_label(disease, df).values.astype(int); rows = []
    for vname, drop_keep in variants.items():
        feats = drop_keep(cfg); num = [c for c in cfg["numeric_features"] if c in feats]; cat = [c for c in cfg["categorical_features"] if c in feats]
        for mname, mk in _models().items():
            t = time.time(); m, s = _cv_auc(df, y, num, cat, mk)
            rows.append({"dataset": label, "variant": vname, "features": ",".join(num + cat), "model": mname, "auc_cv5_mean": round(m, 4), "auc_cv5_sd": round(s, 4)}); print(rows[-1], f"{time.time()-t:.0f}s", flush=True)
    return rows


def part_C():
    rows = []
    allf = lambda c: set(c["numeric_features"]) | set(c["categorical_features"])
    rows += _ablate("diabetes", {"all features": lambda c: allf(c), "without HbA1c": lambda c: allf(c) - {"HbA1c_level"}, "without glucose": lambda c: allf(c) - {"blood_glucose_level"},
                                 "without both labs (screening-type)": lambda c: allf(c) - {"HbA1c_level", "blood_glucose_level"},
                                 "HbA1c + glucose only": lambda c: {"HbA1c_level", "blood_glucose_level"}}, "Diabetes")
    rows += _ablate("cardio", {"all features": lambda c: allf(c), "without cholesterol/glucose labs": lambda c: allf(c) - {"cholesterol", "gluc"},
                               "without BP (ap_hi, ap_lo)": lambda c: allf(c) - {"ap_hi", "ap_lo"}, "BP only (ap_hi, ap_lo)": lambda c: {"ap_hi", "ap_lo"},
                               "without BP and labs": lambda c: allf(c) - {"ap_hi", "ap_lo", "cholesterol", "gluc"}}, "Cardio")
    pd.DataFrame(rows).to_csv(OUT / "C1_ablation_diabetes_cardio.csv", index=False)
    # NHANES: BP định nghĩa nhãn
    d = "hypertension_nhanes_cdc"; cfg = DISEASE_CONFIGS[d]; df = clean(d, load_raw(d), policy="strict_v3").reset_index(drop=True)
    from data_pipeline import get_label
    y = get_label(d, df).values.astype(int); bp = [c for c in cfg["defining_features"] if c in df.columns]
    num0 = [c for c in cfg["numeric_features"]]; cat0 = [c for c in cfg["categorical_features"]]
    nrows = []
    for vname, num in {"features used in benchmark (no BP)": num0, "benchmark features + measured BP (label-defining)": num0 + bp}.items():
        m, s = _cv_auc(df, y, num, cat0, _models()["LogReg"]); nrows.append({"variant": vname, "defining_features_added": ",".join(bp) if "BP" in vname and "no BP" not in vname else "", "model": "LogReg", "auc_cv5_mean": round(m, 4), "auc_cv5_sd": round(s, 4)}); print(nrows[-1], flush=True)
    pd.DataFrame(nrows).to_csv(OUT / "C2_nhanes_label_circularity.csv", index=False)
    # Hypertension Kaggle
    d = "hypertension"; cfg = DISEASE_CONFIGS[d]; df = clean(d, load_raw(d), policy="strict_v3").reset_index(drop=True); y = get_label(d, df).values.astype(int)
    uni = []
    for c in cfg["numeric_features"]:
        v = df[c].astype(float); a = roc_auc_score(y, v.fillna(v.median())); uni.append({"feature": c, "type": "numeric", "univariate_auc": round(max(a, 1 - a), 4)})
    for c in cfg["categorical_features"]:
        te = []
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y):
            mp = pd.Series(y[tr]).groupby(df[c].iloc[tr].values).mean(); te.append(roc_auc_score(y[va], df[c].iloc[va].map(mp).fillna(y[tr].mean())))
        uni.append({"feature": c, "type": "categorical (CV target-encoding)", "univariate_auc": round(float(np.mean(te)), 4)})
    pd.DataFrame(uni).sort_values("univariate_auc", ascending=False).to_csv(OUT / "C3_hypertension_kaggle_univariate.csv", index=False)
    sys_bp = df["Systolic_BP"].astype(float); dia_bp = df["Diastolic_BP"].astype(float)
    meas = ((sys_bp >= 140) | (dia_bp >= 90)).astype(int)
    ct = pd.crosstab(meas, y, normalize="index").round(4)
    ref = {"prevalence_label": round(float(y.mean()), 4), "prevalence_measured_BP_ge_140_90": round(float(meas.mean()), 4),
           "label_rate_when_BP_ge_140_90": round(float(y[meas == 1].mean()), 4), "label_rate_when_BP_lt_140_90": round(float(y[meas == 0].mean()), 4),
           "auc_systolic_bp_alone": round(float(roc_auc_score(y, sys_bp)), 4), "auc_diastolic_bp_alone": round(float(roc_auc_score(y, dia_bp)), 4)}
    fm = {}
    for mname, mk in _models().items():
        fm[mname] = _cv_auc(df, y, cfg["numeric_features"], cfg["categorical_features"], mk)
    ref["cv5_auc_all_features_incl_BP"] = {k: [round(v[0], 4), round(v[1], 4)] for k, v in fm.items()}
    # hoán vị nhãn (LogReg, 3-fold, 20 lần)
    rng = np.random.default_rng(SEED); obs = fm["LogReg"][0]; null = []
    for i in range(20):
        yp = rng.permutation(y); null.append(_cv_auc(df, yp, cfg["numeric_features"], cfg["categorical_features"], _models()["LogReg"], k=3, seed=i)[0]); print("perm", i, round(null[-1], 4), flush=True)
    ref["permutation_null_logreg_cv3_auc"] = {"n_perm": len(null), "mean": round(float(np.mean(null)), 4), "sd": round(float(np.std(null, ddof=1)), 4), "max": round(float(np.max(null)), 4),
                                               "observed_cv5_auc": round(obs, 4), "p_value_add1": round((1 + sum(n >= obs for n in null)) / (1 + len(null)), 4)}
    (OUT / "C3_hypertension_kaggle_label_validity.json").write_text(json.dumps(ref, indent=1), encoding="utf-8"); print(json.dumps(ref, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--parts", default="AB,C"); a = ap.parse_args()
    for p in a.parts.split(","):
        {"AB": part_A_B, "C": part_C}[p]()
